"""Matched two-stage single-port AWGR control with adaptive SOA, pump-return and phase settings."""
from datetime import datetime, timezone
from pathlib import Path
import json
import os
import random
import sys
import time

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PRIOR = STUDY.parent / "monarch-8x8-1h" / "system"
sys.path.insert(0, str(PRIOR))
from qualify import replay

def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def checkpoint(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)

def search():
    meta = json.loads((STUDY / "campaign.json").read_text())
    end = datetime.fromisoformat(meta["deadline_utc"]).timestamp()
    path = HERE / "matched-trials.jsonl"
    base = json.loads((PRIOR / "late-frontier.json").read_text())["high-gain star, matched native brightness"]
    scenarios = {
        "projected-low": (1.4, .15, 27., .032, 96, 1.08),
        "projected-middle": (2.5, .30, 21., .032, 96, 1.08),
        "8x8-device-proxy": (3.3, .35, 13., .032, 96, 1.08),
        "lower-slope": (2.5, .30, 21., .008, 96, 1.08),
        "fresh-weights": (2.5, .30, 21., .032, 1, 1.08),
        "higher-return-loss": (2.5, .30, 21., .032, 96, 6.),
    }
    elites = {name: [] for name in scenarios}
    def retain(row):
        pool = elites[row["scenario"]]
        pool.append((row["score"], row["config"], row["trial"]))
        pool.sort(key=lambda item: item[0])
        del pool[7:]
    i = 0
    if path.exists():
        with path.open() as log:
            for line in log:
                if line.strip():
                    row = json.loads(line)
                    if row["phase"] == "search":
                        retain(row)
                    i = row["trial"] + 1
    axes = {"gain_db": [26,27,27.5,28,28.5,29,29.3,29.55],
            "trim_db": [.18,.33,.46,.60,.72], "u_ret":[.45,.55,.65,.72,.78,.84,.90],
            "terminal_pad":[0,1,2,3], "ridge":[.0008,.002,.005,.012],
            "edge_ps":[1.5,3.,4.,6.]}
    with path.open("a", buffering=1) as log:
        while time.time() < end:
            name = list(scenarios)[i % len(scenarios)]
            port, lap, xt, slope, reads, loss = scenarios[name]
            rng = random.Random(61537 + i)
            pool = elites[name]
            hold = bool(pool) and i // len(scenarios) % 8 == 7
            if hold:
                c = dict(pool[0][1])
                calls = 96 if reads > 1 else 16
                seed = 1937861 + i
            else:
                c = dict(rng.choice(pool)[1] if pool and rng.random()<.76 else base)
                for k, values in axes.items():
                    if rng.random() < .42:
                        c[k] = rng.choice(values)
                calls = 8
                seed = 11472 + (i // (8*len(scenarios))) % 3
            c.update(port_db=port,lap_db=lap,fine_xt=xt,slope=slope,reads=reads,pump_lap_db=loss,
                     bright=180000, samples=384, steps=3, slices=4, streams=2)
            # Full cold fill is used every vector on fresh weights. Short training
            # histories are independently replayed at the declared residence.
            result = replay(c, seed=seed, calls=calls, streams=2)
            stages = result["stages"]
            cost = max(r["fj_per_mac"] for r in stages)
            error = stages[0]["full_rms"]
            gain = min(r["min_local_gain_db"] for r in stages)
            score = cost + 120 * max(0., error-.105) + 90 * max(0., stages[1]["full_rms"]-.16) + 5*max(0.,-.12-gain)
            row = dict(trial=i, utc=utc(), scenario=name, phase="held-out" if hold else "search",
                       parent_trial=pool[0][2] if hold else None, seed=seed, calls=calls, config=c, stages=stages,
                       score=score, physical_awgr_radix=8)
            log.write(json.dumps(row, separators=(",",":"), allow_nan=False)+"\n")
            if not hold:
                retain(row)
            i += 1
            checkpoint(HERE / "status.json", dict(trials=i, updated_utc=utc(), deadline=meta["deadline_utc"],
                       best_search_ids={k:v[0][2] for k,v in elites.items() if v}, complete=False))
        checkpoint(HERE / "status.json", dict(trials=i, updated_utc=utc(), complete=True, deadline=meta["deadline_utc"],
                   best_search_ids={k:v[0][2] for k,v in elites.items() if v}))

if __name__ == "__main__":
    search()
