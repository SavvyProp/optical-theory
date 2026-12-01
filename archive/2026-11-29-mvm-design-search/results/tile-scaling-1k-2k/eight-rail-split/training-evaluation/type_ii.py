"""Type-II weak-field gradient and associative-recall sensitivity for the drawn 128-cell.

Run with OPENBLAS_NUM_THREADS=1 python type_ii.py. Inputs and seed IDs are held
fixed across lengths. No operating point is calibrated on recall episodes.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

from recall import Case, run_case
from write_model import F, N, SFGWriter

HERE = Path(__file__).resolve().parent
MATERIAL = HERE.parents[2] / "spatial-awgr-4h" / "material"
sys.path.insert(0, str(MATERIAL))
from aperture import C_MM_PS, NG_I, NG_P, NG_S  # noqa: E402

PITCH_THZ = .024
EPISODES = 12
LENGTHS_MM = (.35, .375, .5, .75, 4., 5.)


def pair_aperture(length):
    detuning = (np.arange(F) - (F - 1) / 2) * PITCH_THZ
    cycles = ((NG_P - NG_S) * detuning[None, :] + (NG_P - NG_I) * detuning[:, None])
    return np.sinc(length * cycles / C_MM_PS)


def gradient_test(writer):
    rng = np.random.default_rng(47512)
    squared_diff = squared_target = 0.
    cosines = []
    for _ in range(48):
        g, key = rng.standard_normal((2, N))
        requested = np.outer(g, key)
        measured = writer.delta(g, key)
        squared_diff += np.square(measured - requested).sum()
        squared_target += np.square(requested).sum()
        cosines.append(np.vdot(measured, requested)/(np.linalg.norm(measured)*np.linalg.norm(requested)))
    return dict(relative_frobenius=float(np.sqrt(squared_diff/squared_target)),
                mean_directional_cosine=float(np.mean(cosines)))


def association_panel(writer, retain, task):
    rows = defaultdict(list)
    case = Case("type_ii", "scalar", read_floor=.10, retain=retain)
    for seed in range(EPISODES):
        for i, queried, choices, imperfect, metrics in run_case(task, seed, case, writer):
            if i == 128:
                rows[imperfect].append(metrics)
    out = []
    for imperfect, scores in rows.items():
        item = dict(cue_cosine=.70 if imperfect else 1., choices=128, task=task,
                    retention_per_association=retain, episodes=EPISODES)
        for key in ("top1", "value_nrmse", "old_quarter_top1", "new_quarter_top1"):
            dataset = [s[key] for s in scores]
            item[key] = dict(mean=float(np.mean(dataset)), p10=float(np.quantile(dataset, .10)),
                             p90=float(np.quantile(dataset,.90)))
        out.append(item)
    return out


def main():
    rows = []
    for length in LENGTHS_MM:
        aper = pair_aperture(length)
        zero_phase = np.zeros((2,F))
        writer = SFGWriter("scalar", fields=(aper, zero_phase))
        # With a full 66-slot Fourier write, Parseval makes the summed slot energy
        # per antidiagonal equal to its input-pair energy (up to common scaling).
        # This is the uniform-pair field RMS after a separate best scalar write
        # calibration per parity, before applying any DFG read transfer.
        isolated = aper.copy()
        for parity in (0,1):
            current = isolated[:, parity::2]
            current *= current.sum() / np.square(current).sum()
        metrics = dict(length_mm=length, worst_absolute_pair_amplitude=float(np.min(np.abs(aper))),
                       weak_center_power_relative_to_075mm=(length/.75)**2,
                       isolated_write_uniform_pair_rms=float(np.sqrt(np.mean((isolated-1)**2))),
                       decoded_write_then_read=gradient_test(writer), recall=[])
        if length in (.35,.375,.75,5.):
            metrics["recall"] += association_panel(writer, 1., "random")
        if length == .75:
            metrics["recall"] += association_panel(writer, 1., "orthogonal")
        if length == .35:
            metrics["recall"] += association_panel(writer, .995, "random")
            metrics["recall"] += association_panel(writer, 1., "replace")
            metrics["recall"] += association_panel(writer, 1., "orthogonal")
        if length == .75:
            # G is common to both banks. One static gain per native error tooth
            # can partially cancel the nearly row-only weak optical transfer.
            # Set b[k] by a full-grid least-squares fit, before seeing any keys.
            transfer = aper**2
            b = transfer.sum(axis=1) / np.square(transfer).sum(axis=1)
            writer.transfer = b[:, None]*transfer
            metrics["error_comb_preequalized"] = dict(
                min_field_gain_relative_to_central_pair=float(b.min()),
                max_field_gain_relative_to_central_pair=float(b.max()),
                max_to_min_power_db=float(20*np.log10(b.max()/b.min())),
                uniform_error_spectrum_power_multiplier=float(np.mean(b*b)),
                decoded_write_then_read=gradient_test(writer),
                random_recall=association_panel(writer, 1., "random"),
                orthogonal_recall=association_panel(writer, 1., "orthogonal"))
        if length == .35:
            # Sensitivity on the drawn separate returns, independent of the TE0/TE1
            # geometry. Vary quadratic phase on the signal alone while holding the
            # partial-result loop flat. One number is edge-to-center phase per lap.
            normalized = (np.arange(F) - (F-1)/2)/((F-1)/2)
            trials = []
            for edge_mrad in (0., 5., 10., 25., 50.):
                phase = (edge_mrad*1.e-3*normalized**2, np.zeros(F))
                physical = SFGWriter("dispersive", fields=(aper,phase))
                trial = dict(signal_edge_mrad_per_lap=edge_mrad,
                             decoded_write_then_read=gradient_test(physical))
                trials.append(trial)
            metrics["signal_return_curvature_sensitivity"] = trials
        rows.append(metrics)
        print(length, metrics["decoded_write_then_read"], flush=True)
    # Largest continuous central-lobe length at which uniform full-grid error
    # of the calibrated *combined* weak transfer stays within 10% field RMS.
    lo,hi=0.,.75
    for _ in range(45):
        length=(lo+hi)/2
        w = SFGWriter("scalar",fields=(pair_aperture(length),np.zeros((2,F))))
        if np.sqrt(np.mean((w.transfer-1)**2))<=.10:
            lo=length
        else:
            hi=length
    content=dict(pitch_GHz=24.,physical_teeth=F,logical_width=N,group_indices=dict(signal=NG_S,idler=NG_I,pump=NG_P),
                 primary_source="https://www.frontiersin.org/journals/photonics/articles/10.3389/fphot.2022.951949/full",
                 mechanism="Uniform centered grating, weak undepleted SFG and reciprocal weak DFG. First-order group indices from the archived type-II reference. Midpoint timing and common gain calibrated. No residual read-loop curvature, higher dispersion, ASE, absolute conversion-power limit, or parasitics in the transfer. Short lengths reuse the reported group indices as a projection. The row with length 4 mm also models a lossless relative transfer; it is not measured system performance.",
                 recall_definition="Same keyed 12 independent episodes, unit-value squared loss and optical-delta feedback as recall.py. Independent Gaussian 0.10 noise norm on all reads. One effective retention interval between associations.",
                 phases="Flat native returns assumed for this type-II panel. No type-II phase-curvature card exists for the proposed separate native returns.",
                 rate_assumptions="Scalar trims normalize shape only; center power at fixed illumination scales as length squared per conversion. Absolute training power and read gain are unverified.",
                 maximum_length_mm_10pct_uniform_pair_end_to_end_rms=lo, results=rows)
    (HERE/"type_ii.json").write_text(json.dumps(content,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
