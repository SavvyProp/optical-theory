"""Compare one-copy and two-copy matrix residence under the same global workload."""
import json
from pathlib import Path
from statistics import mean

from reconcile import Pricing, price_stage, reconcile


HERE = Path(__file__).resolve().parent


def run():
    sources = {"single": HERE.parent/"qualification/physical-gauss6.json",
               "two_independent": HERE/"dual-control.json",
               "shared_025": HERE/"dual-independent.json",
               "shared_075": HERE/"dual-loss075.json",
               "shared_150": HERE/"dual-loss150.json"}
    cases = {name: reconcile(json.loads(source.read_text())) for name,source in sources.items()}
    rows = []
    for n in (1,2,4,8,16,32,48,96,128,256,1024):
        row = {"global_independent_vectors_per_weight_load": n}
        for name,case in cases.items():
            pair = "pair" in case
            if pair and n%2:
                continue
            stages = []
            for stage in case["stages"]:
                meter = stage["batch_meter" if pair else "raw_meter"]
                cost=price_stage(meter,n//2 if pair else n,1024 if pair else 2048,
                                 Pricing.from_recorded(stage["ledger"]["pricing"]))
                stages.append(cost["total_fj_mac"])
            row[name] = mean(stages)
        rows.append(row)
    (HERE/"batch-cases.json").write_text(json.dumps({
        "scope":"Electrical fJ per useful real MAC. Cold counts change with residence. Noise, refill and gains use the recorded short multi-vector fields.",
        "rows":rows},indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
