"""Matched loaded two-tone DFG drive and pump-return comparisons at width 64."""
import json
from argparse import Namespace
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from simultaneous import run

HERE = Path(__file__).resolve().parent
BASE = HERE / "tight-003.json"
HOLDOUT = HERE / "followup-gain-trim.json"
OUT = HERE / "readout-comparison.json"

def measure(job):
    name, angle, loss, store, seed = job
    p = json.loads(BASE.read_text())["params"]
    # Apply the identical, previously tested gain-margin rule to both matrices.
    p.update(angle=angle, tone_loss=loss, store=store, switch_fill=store, seed=seed, out="")
    p["margins"][1] += 0.12
    result = run(Namespace(**p))
    raw = result["raw"]
    return dict(name=name, angle=angle, read_return_db=loss if store else None, seed=seed,
                area_mm2=result["area_mm2"], native_rms=result["rms"], min_gain_db=result["gain_db"],
                stage_core_fj_mac=result["core_fj_mac"], rails=raw["actual_stage_rails_fj"],
                spurious_fraction=result["omitted_native_sideband_power_fractions"])

def main():
    reference = json.loads(BASE.read_text())
    holdout = json.loads(HOLDOUT.read_text())
    rows = []
    for rec in holdout["measurements"]:
        if rec["extra_stage_two_gain_db"]==0.12:
            rows.append(dict(name="reference", angle=.7, read_return_db=.3,
                seed=rec["seed"], area_mm2=reference["area_mm2"],
                native_rms=rec["two_stage_native_rms"],
                min_gain_db=min(rec["stage_minimum_projected_gain_db"]),
                stage_core_fj_mac=rec["electrical_core_fj_mac_per_stage"],
                rails=rec["electrical_fj_mac_rails_per_stage"],
                spurious_fraction=rec["outside_native_dfg_power_fraction"]))
    scenarios=[
        ("reduced_drive",.60,.3,True),
        ("intermediate_drive",.65,.3,True),
        ("low_loss_return",.70,.1,True),
        ("fresh_read_tones",.70,.3,False),
    ]
    jobs=[(*setting,seed) for setting in scenarios for seed in (101,36117)]
    def save():
        report=dict(
            scope="Two independently seeded dense real matrix pairs. Each uses 24 successive vectors in each of three independent simulations, with unchanged scheduled rate, gain margins, brightness, 4x conversion slope, 0.3 dB SFG mask loops and a fresh matrix compilation for the specified read angle. Two coherent DFG read tones use the existing simultaneous solver and, when stored, a coherent top-up after each vector. Equivalent useful real MACs and area boundary to parent. Same 0.12 dB stage-2 trim for all tests. The 0.1 dB whole-loop DFG loss case is hypothetical; fresh read tone uses one supplied pulse every vector. All precision/gain checks use native-mode projection.",
            parent=BASE.name,baseline_measurements=HOLDOUT.name,measurements=rows,
        )
        OUT.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    with ProcessPoolExecutor(max_workers=4) as pool:
        for row in pool.map(measure,jobs):
            rows.append(row)
            print(row["name"],row["seed"],row["stage_core_fj_mac"],row["native_rms"],row["min_gain_db"],flush=True)
            save()
if __name__=="__main__":
    main()
