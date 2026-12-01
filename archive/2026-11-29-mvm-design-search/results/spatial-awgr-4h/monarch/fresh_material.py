"""Genuinely changing matrices in the frozen, material-specific four-guide core."""
from datetime import datetime, timezone
import json

import numpy as np

from tile_packet import HERE
from fresh_stream import stream
from twin_slip import TwinSlip


def main():
    cases = json.loads((HERE / "same-mode-compensated-lock.json").read_text())["candidates"]
    row = next(x for x in cases if x["case"] == "material-loaded")
    label = "48.35mm2 material fold, fresh programmed W, zero W-specific fit"
    path = HERE / "fresh-material-stream.jsonl"
    done = {r["seed"] for r in map(json.loads, path.open())} if path.exists() else set()
    # Independent chips and matrices. Source and geometry stay at the frozen design.
    with path.open("a", buffering=1) as out:
        for seed, device in [(86605213, 493023), (90259733, 510437), (99291359, 523939)]:
            if seed in done:
                continue
            with np.errstate(over="raise", invalid="raise"):
                r = stream(label, (label, row["settings"], TwinSlip, row["layout"], True),
                           seed, device, 4)
            r["utc"] = datetime.now(timezone.utc).isoformat()
            out.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
