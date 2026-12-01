"""Packed PIC site-area bounds for the four-guide DFG stage with external pump reuse."""

import argparse
from collections import Counter, defaultdict
import json
from math import fsum, isclose, isfinite
from pathlib import Path


HERE = Path(__file__).resolve().parent
LAYOUTS = (
    "Routed-core credit, static input",
    "Routed-core credit, compact planar static input",
    "Routed-core credit, exchange gates",
)
RETURN_SITES = {"Pump bank", "West pump bend", "East pump bend"}
CONTROL_SITES = {"P FLUSH", "P filter", "P trim", "P write"}


def packed_bounds(plans, port_area=None):
    if port_area is not None and (not isfinite(port_area) or port_area < 0):
        raise ValueError("The dedicated area per fiber interface must be finite and nonnegative")
    by_label = {plan["label"]: plan for plan in plans}
    rows = []
    for label in LAYOUTS:
        plan = by_label[label]
        sites = [item["site"] for item in plan["components"]]
        branches = {s["tag"] for s in sites if s["kind"] == "guide"}
        controls = Counter((s["name"], s["tag"]) for s in sites if s["name"] in CONTROL_SITES)
        if (branches != set("ABCD") or
                controls != Counter((name, branch) for name in CONTROL_SITES for branch in branches) or
                Counter(s["name"] for s in sites if s["name"] in RETURN_SITES) != Counter(RETURN_SITES)):
            raise ValueError(f"Unexpected four-branch weight-return inventory in {label}")
        ports = 2 * len(branches)
        for boundary in ("complete_weight_loop_in_fiber", "passive_weight_delay_in_fiber"):
            by_family = defaultdict(list)
            removed = defaultdict(list)
            switches = 0
            for site in sites:
                name, kind = site["name"], site["kind"]
                area = site["w"] * site["h"]
                if name in RETURN_SITES:
                    removed["pump_delay_and_bends"].append(area)
                elif boundary == "complete_weight_loop_in_fiber" and name in CONTROL_SITES:
                    removed["pump_loop_controls"].append(area)
                else:
                    by_family[kind].append(area)
                    switches += kind in ("gate", "register")
            floor = fsum(fsum(values) for values in by_family.values())
            unfilled = plan["clearance_and_unfilled_mm2"]
            if not isclose(floor + fsum(fsum(values) for values in removed.values()) + unfilled,
                           plan["area_mm2"], abs_tol=1e-9, rel_tol=0):
                raise ValueError(f"Component ledger does not reconcile in {label}")
            rows.append(dict(
                placement=label, weight_loop_boundary=boundary, issue_period_ps=plan["period_ps"],
                on_chip_switches=switches, pump_fiber_interfaces=ports,
                on_chip_sites_by_family_mm2={k: fsum(v) for k, v in by_family.items()},
                site_floor_before_interfaces_mm2=floor,
                previous_on_chip_sites_replaced_by_fiber_mm2={k: fsum(v) for k, v in removed.items()},
                standalone_clearance_and_unfilled_mm2=unfilled, standalone_die_mm2=plan["area_mm2"],
                headroom_to_50_mm2=50 - floor,
                floor_including_specified_interfaces_mm2=(
                    None if port_area is None else floor + ports * port_area),
            ))
    return dict(metric="Packed photonic chip area per 64 x 64 four-guide multiplier",
                scope="Dedicated component sites. Add fiber interfaces and any remaining exclusive routing.",
                dedicated_area_per_pump_interface_mm2=port_area, layouts=rows)


def write_report(plans):
    (HERE / "fiber-area.json").write_text(json.dumps(packed_bounds(plans), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interface-area-mm2", type=float,
                        help="Dedicated chip coupling, landing and fanout area per fiber endpoint")
    args = parser.parse_args()
    plans = json.loads((HERE / "plans.json").read_text())
    try:
        result = packed_bounds(plans, args.interface_area_mm2)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
