"""Shared native carrier phases on independent DFG stages, including aligned loads."""

import argparse
import json
from pathlib import Path
from star_stress import stress

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--seeds", type=int, default=2)
args = ap.parse_args()
base = json.loads((HERE / "frozen-star.json").read_text())["config"]
with args.out.open("w") as out:
    for seed in range(args.seeds):
        for kind in [
            "identity_aligned",
            "householder_aligned",
            "aligned",
            "nearly_aligned_full",
            "norm_one_aligned",
            "antialigned_null",
            "identity_peakcode",
            "rank_one_random",
            "dense",
            "orthogonal",
            "rank_half",
        ]:
            for rule in ["flat", "rudin_shapiro", "quadratic", "random"]:
                c = dict(base, native_phase_code=rule)
                if kind in ("dense", "orthogonal", "rank_half", "rank_one_random"):
                    calls, streams, depth = 8, 2, 2
                else:
                    calls, streams, depth = 4, 1, 1
                r = stress(c, 732154 + seed, kind, calls, streams, depth)
                out.write(
                    json.dumps(dict(native_phase_code=rule, **r), allow_nan=False)
                    + "\n"
                )
                out.flush()
