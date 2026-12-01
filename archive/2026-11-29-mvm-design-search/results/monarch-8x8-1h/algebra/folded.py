"""Focused held-out field runs and explicit little/big native-port ledger."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from native_guards import coarse_stats, target_matrix, waveform


def extract_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", required=True, type=int)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--nvec", type=int, default=6)
    ap.add_argument("--filter-phase", action="store_true")
    return ap.parse_args()


def main():
    args = extract_args()
    n = args.n
    with args.out.open("w") as out:
        for a, b in [(8, 8), (4, 8), (8, 4)]:
            s = n // a
            widths = [1, 2, 4] if n == 64 else [1, 2]
            tasks = itertools.product(
                range(args.seeds), widths, ["dense", "anti"], [30, 40]
            )
            for num, periods, mat, db in tasks:
                seed = 73107 + num
                w = target_matrix(n, mat, seed)
                rg = np.random.default_rng(seed + 1)
                x = rg.choice([-1.0, 1.0], size=(args.nvec, n))
                h = 10 ** (-db / 20)
                # In an optional sensitivity case, independent phase slips
                # occur for each physical partial field after calibration.
                ph = None
                if args.filter_phase:
                    ph = np.exp(1j * np.deg2rad(2) * rg.normal(size=(n // b, n // a)))
                shape = "hann"
                edge = (s - b + 1) / 2
                roll = min(1.5, 0.65 * (s - b + 1))
                result = waveform(
                    w,
                    x,
                    a,
                    b,
                    s,
                    periods,
                    shape,
                    edge,
                    roll,
                    h,
                    True,
                    0,
                    relative_phase=ph,
                )
                row = dict(
                    **coarse_stats(n, a, b, s),
                    input_port_panel_count=(n // a) // 8,
                    output_port_panel_count=(n // b) // 8,
                    physical_phase_sigma_deg=2 if ph is not None else 0,
                    matrix=mat,
                    seed=seed,
                    envelope=shape,
                    active_periods=periods,
                    rejection_db=db,
                    nvec=args.nvec,
                    **result
                )
                out.write(json.dumps(row) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
