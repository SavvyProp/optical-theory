"""Compare source, delivery, workload, RF duty and standalone boundaries on a physical replay."""
import argparse
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from statistics import fmean

from ledger import Pricing, price_stage
from pricing_bridge import reprice_document


def scenarios(p=None,wr=96,ar=2048,vectors_per_issue=1):
    p = p or Pricing()
    issue_unit="vector" if vectors_per_issue==1 else "same-matrix pair of independent vectors"
    return [
        ("nominal", "Source, delivery, residence and reuse recorded for this replay.", p, wr, ar),
        ("on_chip", "Prepared pump light at the replenishment couplers plus electrical loads.",
         p.on_chip_pumps(), wr, ar),
        ("electrical_10pct_1p5db", "Optional source-electricity estimate with 10% pump sources and 1.5 dB fresh ingress.",
         replace(p.on_chip_pumps(),pump_source_efficiency=.10,pump_delivery_db=1.5), wr, ar),
        ("source_25pct", "25% emitter with the same ingress and physically simulated feedback.", replace(p, weight_source_efficiency=None, amplifier_source_efficiency=None, pump_source_efficiency=.25), wr, ar),
        ("source_25pct_core", "25% emitter and zero additional fresh delivery loss; historic injection boundary on these physical waveforms.", replace(p, weight_source_efficiency=None, amplifier_source_efficiency=None, pump_source_efficiency=.25, pump_delivery_db=0.), wr, ar),
        ("source_5pct", "5% emitter, keeping both optical return paths and the fresh ingress.", replace(p, weight_source_efficiency=None, amplifier_source_efficiency=None, pump_source_efficiency=.05), wr, ar),
        ("separate_sources", "5% encoded-weight source and 25% amplifier-pulse source before the recorded ingress.", replace(p, weight_source_efficiency=.05, amplifier_source_efficiency=.25), wr, ar),
        ("source_preparation", "50% weight preparation throughput and 75% gain-pulse preparation throughput before the recorded ingress.", replace(p, weight_preparation_efficiency=.50, amplifier_pulse_efficiency=.75), wr, ar),
        ("end_to_end_sources", "5% wall-to-injected-weight and 10% wall-to-injected-amplifier efficiency inclusive of delivery and preparation.", replace(p, pump_delivery_db=0., weight_source_efficiency=.05, amplifier_source_efficiency=.10), wr, ar),
        ("one_read_all_cold", f"One {issue_unit} after all three pump reservoirs were emptied.", p, 1, 1),
        ("fresh_matrix", f"One {issue_unit} per fresh weight matrix through the installed coupler, continuing the amplifier reservoirs.", p, 1, ar),
        ("same_96_all_reset", "Reset weight and amplifier reservoirs every 96 vectors.", p, 96//vectors_per_issue, 96//vectors_per_issue),
        ("same_2048", "One matrix and amplifier pump set held across 2,048 vectors.", p, 2048//vectors_per_issue, 2048//vectors_per_issue),
        ("fully_warm", "Hot source commands only, assuming continued operation and retention.", p, None, None),
        ("rf_35pct", "35% conversion from RF driver supply to the required terminated waveform.", replace(p, rf_efficiency=.35), wr, ar),
        ("rf_idle_10mw", "Add 10 mW standing power per independently driven RF line at full throughput.", replace(p, rf_idle_mw_per_channel=10.), wr, ar),
        ("ten_pct_duty", "10% utilization in bursts; event-driven hardware, zero specified standing load, unchanged pump residence.", replace(p, utilization=.10), wr, ar),
        ("rf_idle_10mw_ten_pct_duty", "10 mW standing power per RF line maintained between bursts at 10% utilization.", replace(p, rf_idle_mw_per_channel=10., utilization=.10), wr, ar),
        ("rf_all_in_336mw", "Replace the RF supply model with an illustrative always-on 336 mW per physical line at full throughput.", replace(p, rf_all_in_mw_per_channel=336.), wr, ar),
        ("standalone_x", "Charge initial 1540 nm optical carrier once at 25% source efficiency and 1 dB fresh delivery loss.", replace(p, charge_native_source=True), wr, ar),
    ]


def build(raw, custom=None):
    if raw.get("status") != "ok" or len(raw.get("stages", [])) != 2:
        raise ValueError("Sensitivity requires a completed two-stage optical replay with raw meters.")
    if "rf_driver" in raw:
        raw = reprice_document(raw)
    cfg = raw["settings"]
    paired="pair" in raw
    vectors_per_issue=2 if paired else 1
    circuits=1 if raw.get("temporal_proxy") else vectors_per_issue
    guide_sites=64 if raw.get("single_parity") else 128
    meters = []
    for stage in raw["stages"]:
        meter = dict(stage["batch_meter" if paired else "raw_meter"])
        # Older qualification records predate the physical-channel field. Keep
        # the optical trace intact and reconstruct from its actual RF grouping.
        group = cfg["rf_group"]
        channels = circuits*(2*math.ceil(guide_sites/group) + 2*math.ceil(8/group))
        if "rf_driver_channels" in meter and meter["rf_driver_channels"] != channels:
            raise ValueError("Recorded RF group and physical driver count disagree.")
        meter["rf_driver_channels"] = channels
        meters.append(meter)
    base = Pricing.from_recorded(raw["stages"][0].get("ledger",{}).get("pricing",{}))
    entries = scenarios(base,cfg["reads"],cfg["amplifier_reads"],vectors_per_issue)
    if custom is not None:
        entries.append(("custom", "User-supplied partial or complete electrical price parameters.",
                        replace(base,**custom), cfg["reads"], cfg["amplifier_reads"]))
    cases = {}
    for name, description, p, wr, ar in entries:
        stages = [price_stage(m, wr, ar, p) for m in meters]
        costs = [s["total_fj_mac"] for s in stages]
        parts = {k: fmean(s["parts_fj_mac"][k] for s in stages) for k in stages[0]["parts_fj_mac"]}
        if not math.isclose(sum(parts.values()), fmean(costs)):
            raise ValueError("Sum of component prices differs from the stage mean.")
        # A nonoverlapped matrix calibration stalls physical issue. Its
        # electrical injection cost was already amortized in the weight price.
        # A fully resident matrix incurs neither repeated calibration nor stall.
        dwell_per_issue = raw.get("matrix_calibration",{}).get("calibration_ns",0.) / wr if wr else 0.
        intervals = [m["issue_ns"] / p.utilization + dwell_per_issue for m in meters]
        watts = [v * m["macs"] * 1e-6 / t for v,m,t in zip(costs,meters,intervals)]
        cases[name] = dict(
            description=description, read_horizon=dict(weights=wr, amplifiers=ar),
            read_horizon_unit="paired issues" if paired else "vectors",pricing=asdict(p),pump_boundary=p.pump_boundary,
            stage_fj_mac=costs, mean_stage_fj_mac=fmean(costs), mean_parts_fj_mac=parts,
            scheduled_ns_per_issue=intervals[0],stage_operating_watts=watts,cascade_operating_watts=sum(watts))
    nominal = cases["nominal"]["mean_stage_fj_mac"]
    for row in cases.values():
        row["change_from_nominal_fj_mac"] = row["mean_stage_fj_mac"]-nominal
    return dict(
        material=cfg.get("material_card", raw.get("material")), guide_mm=cfg["length_mm"],
        issue_ns=meters[0]["issue_ns"], useful_real_macs_per_vector=meters[0]["macs"]//vectors_per_issue,
        useful_real_macs_per_issue=meters[0]["macs"],vectors_per_issue=vectors_per_issue,
        installed_rf_driver_channels=meters[0]["rf_driver_channels"],
        rf_schedule=raw.get("rf_schedule","as supplied in the raw meter"),
        weight_return_db=cfg["return_db"], amplifier_return_db=(cfg["return_db"] if
            cfg["amplifier_return_db"] is None else cfg["amplifier_return_db"]),
        scope="Every row uses identical optical fields and physical return loss. Cold/hot workload changes are energy projections. Duty repricing assumes unchanged packet behavior within bursts. Measured wall-to-chip shaped efficiency can replace the separate source, preparation and delivery factors.",
        cases=cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pricing", type=Path, help="Optional JSON mapping of Pricing keys for a custom case.")
    args = parser.parse_args()
    raw = json.loads(args.raw.read_text())
    custom = json.loads(args.pricing.read_text()) if args.pricing else None
    panel = build(raw, custom)
    panel["raw_filename"] = args.raw.name
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(panel, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
