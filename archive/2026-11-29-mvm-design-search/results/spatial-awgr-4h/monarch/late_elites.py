"""Audit three pre-existing adaptive proposals under fixed independent 96-read chips."""
import datetime
import json

import numpy as np

from run_digest import records
from semantic_adaptive import build
from tile_packet import HERE, replay
from iq_pair import replay as replay_iq


def main():
    where = HERE / "late-exploratory-lock.json"
    trials = (238, 150, 166)
    if where.exists():
        lock = json.loads(where.read_text())
    else:
        chosen = [r for r in records(HERE / "semantic-v3-trials.jsonl.gz") if r["trial"] in trials]
        chosen.sort(key=lambda r: trials.index(r["trial"]))
        lock = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "purpose": "Exploratory post-freeze confirmation. Independent 96-read chip pairs, actual mask supports, cold price for two reservoirs on the paired staggered chart.",
                "items": [{"trial": r["trial"], "kind": r["kind"], "proposal": r["proposal"],
                           "family": r["family"]} for r in chosen],
                "independent_seeds": [[66103169, 547019], [88298561, 571829]]}
        where.write_text(json.dumps(lock, indent=1))
    fp = HERE / "late-exploratory-holdouts.jsonl"
    done = {(r["trial"], r["seed"]) for r in records(fp)} if fp.exists() else set()
    with fp.open("a", buffering=1) as out:
        for seed, device in lock["independent_seeds"]:
            for row in lock["items"]:
                t = row["trial"]
                if (t, seed) in done:
                    continue
                c = dict(row["proposal"], reads=96, device_seed=device, strict_source=True,
                         return_calibration="nominal", record_source_ledger=True)
                if t == 238:
                    c.update(reservoir_interleave=2, image_copies=2)
                try:
                    c, g, cl = build(row["kind"], c)
                    with np.errstate(over="raise", invalid="raise"):
                        result = replay_iq(c, seed, 96, factory=cl) if t == 238 else replay(c, seed, 96, 1, factory=cl)
                    r = {"layout": g, "result": result}
                except (ValueError, ArithmeticError) as exc:
                    r = {"result": {"failed": str(exc), "settings": c}}
                r.update(case=row["family"], trial=t, seed=seed, device_layer_seeds=[device, device+1],
                         utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
                out.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
