"""Check a +0.24 dB operating margin on the two-band 12.5 GHz finalist."""
from datetime import datetime, timezone
import json
import numpy as np
from semantic_adaptive import build
from iq_pair import replay
from tile_packet import HERE

path = HERE / "late-spectral-margin.jsonl"
source = json.loads((HERE / "late-exploratory-lock.json").read_text())
row = next(x for x in source["items"] if x["trial"] == 238)
done = {r["seed"] for r in map(json.loads, path.open())} if path.exists() else set()
with path.open("a", buffering=1) as out:
    for seed, device in [(61368859, 620327), (80521873, 645311)]:
        if seed in done:
            continue
        c = dict(row["proposal"], reads=96, device_seed=device, strict_source=True, return_calibration="nominal",
                 record_source_ledger=True, reservoir_interleave=2, image_copies=2)
        c["deployment_trim_db"] += .24
        c, g, cl = build(row["kind"], c)
        with np.errstate(over="raise", invalid="raise"):
            result = replay(c, seed, 32, factory=cl)
        r = dict(case="spectral 12.5 GHz, additional +0.24 dB trim", seed=seed, device=device, layout=g,
                 result=result, utc=datetime.now(timezone.utc).isoformat())
        out.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
