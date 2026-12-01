"""Inventory a finished tooth-budget search and recheck its recorded spectral contracts."""
import argparse
from collections import Counter
import json
from pathlib import Path

from optimize_mvm import open_result, save_json, usable
from tooth_budget import eligibility


def inventory(root):
    settings=json.loads((root/"status.json").read_text())
    if not settings["complete"]:
        raise ValueError("The timed search is still running")
    workers={}
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not any(d.glob("trials.jsonl*")):
            continue
        counts=Counter()
        regimes=Counter()
        errors=Counter()
        unique=set()
        with open_result(d/"trials.jsonl") as log:
            for line in log:
                row=json.loads(line)
                if "error" in row:
                    errors[row["error"]]+=1
                    continue
                counts["evaluations"]+=1
                unique.add((row["provider"],json.dumps(row["config"],sort_keys=True)))
                caps,band=eligibility(row["spectrum"],settings["caps"])
                if caps!=row["caps"] or band!=row["band_class"] or not caps:
                    raise ValueError(f"Ineligible search record in {d.name} at trial {row.get('trial')}")
                r=row["result"]
                if usable(r):
                    counts["complete_field_trials"]+=1
                    if r["visits"]*2*row["spectrum"]["pump_teeth"] < row["dimension"]**2:
                        raise ValueError("Weight capacity below the arbitrary-matrix bound")
                else:
                    counts["screens_and_controls"]+=1
                regimes[band]+=1
        workers[d.name]=dict(**counts,unique_provider_configs=len(unique),errors=dict(errors),band_counts=dict(regimes))
    return dict(requested_seconds=settings["requested_seconds"],wall_seconds=settings["wall_seconds"],
                successful_evaluations=sum(w.get("evaluations",0) for w in workers.values()),
                complete_field_trials=sum(w.get("complete_field_trials",0) for w in workers.values()),
                screens_and_controls=sum(w.get("screens_and_controls",0) for w in workers.values()),
                evaluation_errors=sum(sum(w["errors"].values()) for w in workers.values()),workers=workers)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    save_json(args.root/"inventory.json",inventory(args.root))
