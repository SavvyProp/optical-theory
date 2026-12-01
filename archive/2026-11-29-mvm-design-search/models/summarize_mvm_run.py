"""Account for search iterations, deduplicated parameter sets and repaired evaluator failures."""
import argparse
import hashlib
import json
import platform
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from optimize_mvm import open_result,save_json,usable
from verify_mvm import records


def sig(row):
    return row.get("provider",""),json.dumps(row.get("config",{}),sort_keys=True)


def account(root):
    groups = {}
    unique,all_failed,recovered = set(),set(),set()
    controls = {}
    for folder in ("mvm-hour","mvm-archive","mvm-extensions","mvm-charge","mvm-refinement"):
        path = root/folder
        with open_result(path/"status.json") as source:
            status = json.load(source)
        counts,errors = Counter(),Counter()
        local = set()
        for row in records(path/"trials.jsonl"):
            signature=sig(row)
            if "error" in row:
                errors[row["error"]] += 1
                all_failed.add(signature)
                continue
            r=row["result"]
            family=row["config"].get("design",row["config"].get("kind",row.get("provider")))
            counts[family]+=1
            local.add(signature)
            if not usable(r) and r.get("feasible") and isinstance(r.get("rms"),(int,float)):
                k=(r["architecture"],r["boundary"],r["precision_basis"])
                block=controls.setdefault(k,dict(trials=0,under_ten_pct=0,lowest_energy=None,energy_at_ten_pct=None))
                block["trials"]+=1
                if block["lowest_energy"] is None or r["energy_fj_mac"]<block["lowest_energy"]["energy_fj_mac"]:
                    block["lowest_energy"]=dict(energy_fj_mac=r["energy_fj_mac"],rms=r["rms"],config=row["config"])
                if r["rms"]<=.1:
                    block["under_ten_pct"]+=1
                    if block["energy_at_ten_pct"] is None or r["energy_fj_mac"]<block["energy_at_ten_pct"]["energy_fj_mac"]:
                        block["energy_at_ten_pct"]=dict(energy_fj_mac=r["energy_fj_mac"],rms=r["rms"],config=row["config"])
        unique.update(local)
        groups[folder]=dict(started_utc=status["started_utc"],updated_utc=status["updated_utc"],wall_seconds=status["wall_seconds"],
                            complete=status["complete"],successful_log_rows=sum(counts.values()),by_family=counts,
                            errors=errors,unique_successful_parameter_sets=len(local),status_trials=status["trials"])
    for row in records(root/"mvm-hour"/"recovered.jsonl"):
        recovered.add(sig(row))
    supplemental={}
    for path in sorted((root/"mvm-hour").glob("*.jsonl*")):
        name=path.name.removesuffix(".gz")
        if any(word in name for word in ("scout","polish","neighbors","one-idler","sweep","crossover")):
            supplemental[name]=sum(1 for r in records(path) if "result" in r)
    models = Path(__file__).resolve().parent
    return dict(workers=groups,successful_optimizer_log_rows=sum(v["successful_log_rows"] for v in groups.values()),
                unique_successful_provider_parameter_sets=len(unique),successful_or_recovered_unique_sets=len(unique|recovered),
                failed_calls=sum(sum(v["errors"].values()) for v in groups.values()),
                unique_failed_provider_parameter_sets=len(all_failed),recovered_unique=len(recovered),
                missing_recoveries=len(all_failed-recovered),supplemental_search_rows=supplemental,
                reporting_environment=dict(python=platform.python_version(),numpy=version("numpy"),scipy=version("scipy")),
                final_model_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(models.glob("*.py"))},
                qualifications=[dict(architecture=k[0],boundary=k[1],precision_basis=k[2],**v) for k,v in controls.items()])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("results"))
    args=p.parse_args()
    save_json(args.root/"mvm-hour"/"run-summary.json",account(args.root))
