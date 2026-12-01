"""Determine whether a common emitter efficiency could reach the electrical target."""
from dataclasses import replace
from statistics import fmean

from ledger import Pricing, price_stage


def threshold(records, target_fj_mac=10., pricing=None):
    """Hold simulated delivered fields, optical paths and RF settings fixed."""
    p = pricing or Pricing.from_recorded(records[0]["ledger"]["pricing"])
    unit = replace(p, pump_source_efficiency=1., weight_source_efficiency=None,
                   amplifier_source_efficiency=None)
    priced = [price_stage(s["batch_meter"] if "batch_meter" in s else s["raw_meter"], s["ledger"]["weights_reads"],
                          s["ledger"]["amplifier_reads"], unit) for s in records]
    optics = ("matrix_weight_pump", "row_pump", "input_pump")
    optical = fmean(sum(r["parts_fj_mac"][k] for k in optics) for r in priced)
    fixed = fmean(sum(v for k,v in r["parts_fj_mac"].items() if k not in optics) for r in priced)
    gap = target_fj_mac - fixed
    required = optical / gap if gap > 0 else None
    return dict(target_fj_mac=target_fj_mac, fixed_fj_mac=fixed, optical_at_unity_fj_mac=optical,
                total_at_unity_fj_mac=fixed+optical, common_source_efficiency_required=required,
                reachable_by_source_alone=required is not None and required <= 1.)
