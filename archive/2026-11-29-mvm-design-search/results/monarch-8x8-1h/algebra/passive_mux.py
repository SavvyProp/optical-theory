"""Power-complementary native output mux versus independent transfer objectives."""

import json
from pathlib import Path
import numpy as np
from native_guards import target_matrix, waveform

HERE = Path(__file__).resolve().parent
with (HERE / "passive-mux.jsonl").open("w") as out:
    for n in (64, 128):
        for a, b in [(8, 8), (4, 8), (8, 4)]:
            s = n // a
            edge = (s - b + 1) / 2
            roll = min(1.5, 0.65 * (s - b + 1))
            for k in range(3 if n == 64 else 1):
                seed = 73107 + k
                w = target_matrix(n, "dense", seed)
                rg = np.random.default_rng(seed + 1)
                x = rg.choice([-1.0, 1.0], size=(6, n))
                ph = np.exp(1j * np.deg2rad(2) * rg.normal(size=(n // b, n // a)))
                for phy in [True, False]:
                    v = waveform(
                        w,
                        x,
                        a,
                        b,
                        s,
                        1,
                        "hann",
                        edge,
                        roll,
                        10 ** (-30 / 20),
                        True,
                        0,
                        relative_phase=ph,
                        passive_mux=phy,
                    )
                    out.write(
                        json.dumps(dict(n=n, a=a, b=b, seed=seed, passive_mux=phy, **v))
                        + "\n"
                    )
                    out.flush()
