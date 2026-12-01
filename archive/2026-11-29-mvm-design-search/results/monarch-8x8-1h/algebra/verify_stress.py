"""Recheck limiting matrices under finer propagation and bounded matrix norm."""

import json
from pathlib import Path
from star_stress import stress

HERE = Path(__file__).resolve().parent
cfg = json.loads((HERE / "frozen-star.json").read_text())["config"]
cases = [
    "aligned",
    "antialigned_null",
    "householder",
    "householder_aligned",
    "dense_contracted",
    "dense_contracted_aligned",
    "nearly_aligned_full",
    "nearly_aligned_null",
    "norm_one_aligned",
]
with (HERE / "star-stress-refinement.jsonl").open("w") as out:
    for name in cases:
        for fs, sub in ((384, 4), (768, 8)):
            c = dict(cfg, samples=fs, slices=sub, steps=5)
            r = stress(c, 1943767, name, 4, 1, 1)
            out.write(
                json.dumps(dict(samples=fs, slices=sub, **r), allow_nan=False) + "\n"
            )
            out.flush()
