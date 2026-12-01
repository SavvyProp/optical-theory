"""Delayed selective copy and a decayed signed-attention (Mamba-2 core) control.

Run OPENBLAS_NUM_THREADS=1 python tolerance.py from this directory.
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "tile-scaling-1k-2k/eight-rail-split/training-evaluation"
sys.path.insert(0, str(PREVIOUS))
from recall import WIDTH, episode, normalize, score

DELAYS = (1, 4, 8, 16, 32, 64, 128)
SEEDS = tuple(range(12))


def summarize(groups, dimensions):
    rows = []
    for case, episodes in groups.items():
        metrics = {}
        for k in episodes[0]:
            x = [r[k] for r in episodes]
            metrics[k] = dict(mean=float(np.mean(x)), sd_episodes=float(np.std(x, ddof=1)))
        rows.append(dict(zip(dimensions, case), metrics=metrics))
    return rows


def copy_trials():
    # The marker writes the supplied value, and an ideal "hold" bypasses every
    # distractor. A finite closed gate mixes in a distractor with weight 1-a.
    # Every row of the bank is an independent latest-value trajectory.
    cases = [(1., s, relative) for s in (0., .01, .03, .10, .15)
             for relative in ("nominal", "actual") if s or relative == "nominal"]
    cases += [(.995, s, "nominal") for s in (0., .03, .15)]
    records = defaultdict(list)
    for seed in SEEDS:
        rng = np.random.default_rng([11823, seed])
        values = normalize(rng.standard_normal((WIDTH,WIDTH)))
        state = {case:values.copy() for case in cases}
        for step in range(1, max(DELAYS)+1):
            distraction = normalize(rng.standard_normal(values.shape))
            noise = rng.standard_normal(values.shape)/np.sqrt(WIDTH)
            for (a, s, relative), h in state.items():
                if a < 1:
                    h *= a
                    h += (1-a)*distraction
                if s:
                    scale = np.linalg.norm(h, axis=1, keepdims=True) if relative == "actual" else 1.
                    h += s * scale * noise
            if step not in DELAYS:
                continue
            read_noise = rng.standard_normal(values.shape)/np.sqrt(WIDTH)
            for key, h in state.items():
                for read in (0., .10, .16):
                    y = h + read * np.linalg.norm(h, axis=1,keepdims=True) * read_noise
                    info = score(y, values, values, np.arange(WIDTH))
                    records[key+(step,read)].append({k:float(info[k]) for k in ("top1","value_nrmse","cosine")})
    return summarize(records, ("retention","state_sigma","state_sigma_reference","delay","read_sigma"))


def recall_trials():
    # The model receives oracle real key and value features. In the notation
    # of Mamba-2/SSD this holds tokenwise dt*A fixed, sets B=k, C=q and
    # absorbs dt into the supplied head input u=v. Omit the skip connection.
    decays = (1., .99, .97, .90)
    sigma = (0., .01, .03, .15)
    cases = [(a,s) for a in decays for s in sigma]
    groups = defaultdict(list)
    for seed in SEEDS:
        keys, values, cues = (a[:WIDTH] for a in episode("random", seed))
        state = {c:np.zeros((WIDTH,WIDTH)) for c in cases}
        rng = np.random.default_rng([78124,seed])
        for k, v in zip(keys, values):
            vk = np.outer(v, k)
            shared_noise = rng.standard_normal((WIDTH,WIDTH))/WIDTH
            for (a,s), h in state.items():
                h *= a
                h += vk
                if s:
                    h += s * np.linalg.norm(h) * shared_noise
        for cosine, q in ((1.,keys),(.7,cues)):
            read_noise = rng.standard_normal(q.shape) / np.sqrt(WIDTH)
            snap_noise = rng.standard_normal((WIDTH,WIDTH)) / WIDTH
            for (a,s), h in state.items():
                baseline = q @ state[a,0.].T
                modes = [(0., 0.), (0., .10), (0., .16)]
                if s == 0:
                    modes.append((.15,0.))
                for snap, read in modes:
                    actual = h + snap * np.linalg.norm(h) * snap_noise if snap else h
                    y = q @ actual.T
                    y += read * np.linalg.norm(y,axis=1,keepdims=True)*read_noise
                    info = score(y,values,values,np.arange(WIDTH))
                    info["relative_to_own_clean"] = np.linalg.norm(y-baseline)/np.linalg.norm(baseline)
                    metrics = ("top1","old_quarter_top1","new_quarter_top1","value_nrmse","relative_to_own_clean")
                    groups[a,s,snap,read,cosine].append({k:float(info[k]) for k in metrics})
    return summarize(groups, ("retention","state_sigma_per_interval","snapshot_sigma","read_sigma","cue_cosine"))


if __name__ == "__main__":
    report = dict(
        width=WIDTH, seeds=SEEDS, delay_steps=DELAYS, dictionary=128,
        selective_copy=copy_trials(),
        copy_protocol="Input-dependent diagonal state with a binary marker: load one arbitrary unit 128-vector on the marker. Each of L independent irrelevant unit vectors then triggers hold. At the end retrieve it against 128 candidate values and measure amplitude. Nonideal hold uses h'=a*h+(1-a)*distractor. All coordinates share the oracle gate. Independent zero-mean isotropic noise is added after each effective interval, with expected Frobenius norm-squared sigma^2 times the squared nominal unit norm or just-updated actual state norm as labeled. Final read error is scaled to actual output norm. Keyed random access, training, RF gates, learned projections, scalar-gate generation, write-entry noise and actual optical impairments are not modeled. For a noiseless hold, a one-key signed additive/delta register (with externally masked zero distractor keys) reads the same copied value. A positive normalized one-key register matches with ideal denominator and masked writes. These are functional checks for selective copy alone; the register lacks random key access.",
        signed_ssd_core=recall_trials(),
        core_protocol="One 128x128 scalar-decay head with signed vector features, S=a*S+v*k^T and y=S*q. This is a restricted SSD/Mamba-2 recurrence; no learned projections, normalization, SiLU gate, convolution, skip, or token-dependent decay. a=1 is the signed linear-attention numerator. Use existing archive's normalized random keys and values and exact or 0.70 cosine cues, all 128 writes scored at load 128 against all values. All decays/cases share episode, Gaussian draws and seed. Each return adds iid zero-mean entry noise with expected squared norm sigma^2 times squared norm of current state after the clean recurrence. Snapshot adds noise only once at scoring. Final read adds iid vector noise relative to just-read output norm. Report task NRMSE vs true values and separately vs own digital state output at same decay. Query family is an architecture control, not an end-to-end LM or hardware measurement.",
        references=["https://arxiv.org/abs/2312.00752","https://arxiv.org/html/2405.21060#S9.SS1"])
    (HERE/"tolerance.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
