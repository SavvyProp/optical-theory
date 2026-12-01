"""Single-token TTT-linear associative recall in one 128 by 128 trainable block.

Run with OPENBLAS_NUM_THREADS=1 python recall.py. No tuning on the test episodes.
"""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WIDTH = 128
CUE_COSINE = 0.70
LOADS = (32, 64, 128, 256)


@dataclass(frozen=True)
class Case:
    name: str
    writer: str
    read_floor: float = 0.
    retain: float = 1.
    write_noise: float = 0.


CASES = (
    Case("digital", "ideal"),
    Case("digital_read_floor", "ideal", .10),
    Case("scalar_writer_only", "scalar"),
    Case("tooth_equalized_writer_only", "tooth"),
    Case("dispersive_writer_only", "dispersive"),
    Case("dispersive_read_floor", "dispersive", .10),
    Case("per_slot_shaper_read_floor", "slot_equalized", .10),
    Case("matched_replay_read_floor", "matched_replay", .10),
    Case("scalar_read_floor", "scalar", .10),
    Case("scalar_read_floor_ret995", "scalar", .10, .995),
    Case("scalar_read_floor_write10", "scalar", .10, 1., .10),
    Case("fixed_template_contrast", "scalar", .10, .84 * 10**(-1.08 / 20)),
)


def normalize(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def episode(task, seed):
    rng = np.random.default_rng([23301, seed, ("orthogonal", "random", "replace").index(task)])
    if task == "random":
        keys = normalize(rng.standard_normal((256, WIDTH)))
    else:
        basis, triangle = np.linalg.qr(rng.standard_normal((WIDTH, WIDTH)))
        keys = basis.T * np.sign(triangle.diagonal())[:, None]
        if task == "replace":
            keys = np.concatenate([keys[:64], keys[:64]])
    values = normalize(rng.standard_normal(keys.shape))
    # Constant cue cosine to its exact key, with an isotropic orthogonal component.
    nuisance = rng.standard_normal(keys.shape)
    nuisance -= (nuisance * keys).sum(axis=1, keepdims=True) * keys
    cues = CUE_COSINE * keys + np.sqrt(1 - CUE_COSINE**2) * normalize(nuisance)
    return keys, values, cues


def read(state, keys, noise, rng):
    result = keys @ state.T
    if noise:
        # Absolute unit-value norm floor, including on reads of nearly empty memory.
        result += noise / np.sqrt(WIDTH) * rng.standard_normal(result.shape)
    return result


def score(output, targets, dictionary, labels):
    dots = output @ dictionary.T
    winning = dots.argmax(axis=1)
    correct = (winning == labels)
    diff = output - targets
    norms = np.linalg.norm(output, axis=1)
    cosine = (output * targets).sum(axis=1) / np.maximum(norms, 1.e-300)
    quarter = max(1, len(labels)//4)
    return dict(top1=correct.mean(), old_quarter_top1=correct[:quarter].mean(),
                new_quarter_top1=correct[-quarter:].mean(),
                value_nrmse=np.linalg.norm(diff)/np.linalg.norm(targets),
                old_quarter_nrmse=np.linalg.norm(diff[:quarter])/np.sqrt(quarter),
                new_quarter_nrmse=np.linalg.norm(diff[-quarter:])/np.sqrt(quarter),
                cosine=cosine.mean())


def run_case(task, seed, case, writer):
    keys, values, cues = episode(task, seed)
    # Common random numbers for matched read/write variants.
    token_noise = np.random.default_rng([32841, seed])
    write_noise = np.random.default_rng([37675, seed])
    state = np.zeros((WIDTH, WIDTH))
    scores = []
    for i, (key, value) in enumerate(zip(keys, values), 1):
        # One effective memory interval between two writes, never 66 decrements per token.
        state *= case.retain
        prediction = read(state, key, case.read_floor, token_noise)
        residual = value - prediction
        inc = np.outer(residual, key) if writer is None else writer.delta(residual, key)
        if case.write_noise:
            # Isotropic decoded write perturbation in units of requested update Frobenius norm.
            inc += case.write_noise * np.linalg.norm(residual) / WIDTH * write_noise.standard_normal(state.shape)
        state += inc
        if (task == "replace" and i != 128) or (task != "replace" and i not in LOADS):
            continue
        # Replacements have the old values as explicit distractors, so simply returning
        # the previous answer is penalized. Means are evaluated over the latest 64 keys.
        labels = np.arange(i//2, i) if task == "replace" else np.arange(i)
        for imperfect, probes in enumerate((keys[labels], cues[labels])):
            rng = np.random.default_rng([43187, seed, i, imperfect])
            output = read(state, probes, case.read_floor, rng)
            metrics = score(output, values[labels], values[:i], labels)
            scores.append((i, int(len(labels)), len(values[:i]), imperfect, metrics))
    return scores


def store_results(episodes, selected, tasks):
    # Lazy import permits a standalone digital-control run with just NumPy.
    writers = {"ideal": None}
    physical = {c.writer for c in selected} - {"ideal"}
    if physical:
        from write_model import SFGWriter
        writers.update({mode: SFGWriter(mode=mode) for mode in sorted(physical)})
    grouped = defaultdict(list)
    for seed in range(episodes):
        for task in tasks:
            for case in selected:
                if case.name == "fixed_template_contrast" and task != "orthogonal":
                    continue
                for i, tested, candidates, imperfect, metrics in run_case(task, seed, case, writers[case.writer]):
                    grouped[(task, i, tested, candidates, case.name, imperfect)].append(metrics)
    result = []
    for (task, i, tested, candidates, case, imperfect), rows in grouped.items():
        summaries = {}
        for key in rows[0]:
            vals = np.array([r[key] for r in rows])
            summaries[key] = {"mean": float(vals.mean()), "p10": float(np.quantile(vals,.1)),
                              "p90": float(np.quantile(vals,.9))}
        result.append(dict(task=task, writes=i, keys_queried_per_episode=tested, choices=candidates,
                           chance=1/candidates, case=case, cue_cosine=CUE_COSINE if imperfect else 1.,
                           metrics=summaries))
    return dict(
        width=WIDTH, episodes=episodes, seed_ids=list(range(episodes)), learning_rate=1.,
        cases=[asdict(case) for case in selected],
        scope="TTT-linear squared loss with normalized real keys and values. State starts at zero. Each step uses its own read of the old state. Scores are measured after the last write at each load. No decoder fit, temperature or output rescaling. No network checkpoint.",
        uncertainty="Mean and 10th/90th percentiles across independent episodes. Each candidate dictionary is local to its episode; within-episode queries share the same stored state.",
        optical_limits="Modeled weak-signal SFG and reciprocal DFG transfer of an archived same-polarization TE0/TE1 intermodal coupon as a proxy for the drawn type-II guide. Decoded logical state evolves linearly with each optical increment. Gain trims use the modeled transfer, independent of test keys/values. Scalar and tooth modes assume flat/corrected return dispersion; dispersive and slot_equalized use the archived curved read return. Per-slot shaper is an optimistic calibration bound. Matched replay adds visit-dependent phase compensation on the saved input and error combs. The model assumes temporally overlapping periodic spectral packets or a cyclic replay guard covering the 20.52 ps maximum input shift across 66 visits. None is a measured 128-by-128 write or a loaded material read. Read_floor is an assumed per-access iid real Gaussian error in units of unit target-vector norm, including pre-write reads. 0.10 is informed only in magnitude by the different 1024-wide, dense-matrix selected 9 mm forward replay (10.28% full-field RMS). The selected 128 block has no measured read floor. write_noise is an optional independent decoded update sensitivity, not measured writer noise.",
        retention_limits="Each retain factor is an assumed coherent field survival per interval between writes. It is applied to all prior associations, before the pre-update read. 0.995 is a sensitivity. The frozen original-template example applies 0.84 × 10^(−1.08/20) to changes away from the zero initial state once per interval; real optical round trips per association depend on scheduling. Reads for scoring are non-destructive probes of the same stored state.",
        sources=["../../../../archive/2026-11-25-mvm/notes/hankel_online_recall.py",
                 "../../../native-dfg-layout/topology/ttt_replay.py",
                 "../rf9-selected-heldout-L2.json", "write_model.py"], results=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes",type=int,default=12)
    parser.add_argument("--cases",nargs="+",choices=[case.name for case in CASES])
    parser.add_argument("--tasks",nargs="+",choices=("orthogonal","random","replace"),
                        default=["orthogonal","random","replace"])
    parser.add_argument("--output",type=Path,default=HERE/"recall.json")
    opt = parser.parse_args()
    selected = [case for case in CASES if opt.cases is None or case.name in opt.cases]
    if opt.episodes < 1:
        parser.error("--episodes must be positive")
    result = store_results(opt.episodes, selected, opt.tasks)
    opt.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
