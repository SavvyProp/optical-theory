"""Price the two row schedules and translate writer counts into issue slots."""
import argparse
import json
from pathlib import Path
from statistics import mean

from optical_model import CARDS, STUDY, cost_per_read


HERE = Path(__file__).resolve().parent


def readout(path):
    receipt = json.loads(path.read_text())
    d, stages = receipt["design"], receipt["stages"]
    r = stages[0]["resources"]
    total = d["size"]**2
    # Matrix program changes, while generic gain reservoirs remain warm.
    changed_matrix = [cost_per_read(s, d, float("inf")) + 1000*(s["matrix_cold_pj"]-s["matrix_hot_pj"])/total
                      for s in stages]
    return {
        "seed": receipt["simulation"]["seed"], "vectors": receipt["simulation"]["calls"],
        "rows_per_step": d["rows"], "steps": d["size"]//d["rows"], "slot_ps": r["slot_ps"],
        "issue_ns": r["issue_ns"], "complex_tmac_s": r["complex_tmac_s"],
        "packed_sites_mm2": r["sites_mm2"], "component_allocation_mm2": r["component_mm2"],
        "facet_floor_mm2_at_127um_four_sides": r["four_edge_port_floor_mm2"],
        "complex_tmac_s_per_packed_mm2": r["complex_tmac_s"]/r["sites_mm2"],
        "matrix_guides": r["matrix_guides"], "all_nonlinear_guides": r["total_guides"],
        "weight_loops": r["weight_loops"], "packets_per_loop": r["weight_packets_per_loop"],
        "fj_per_complex_mac": {str(n): mean(cost_per_read(s, d, n) for s in stages) for n in (1,8,96)},
        "steady_fj_per_complex_mac": mean(cost_per_read(s, d, float("inf")) for s in stages),
        "fresh_matrix_warm_amplifiers_fj_per_complex_mac": mean(changed_matrix),
        "field_rms_by_stage": [s["optical_field"]["rms"] for s in stages],
        "complex_coordinate_rms_by_stage": [s["coordinates"]["rms"] for s in stages],
        "weakest_local_gain_db": min(s["stage_transfer"]["min_gain_db"] for s in stages),
    }


def compare():
    d = json.loads((HERE / "design.json").read_text())
    files = {"full_rail_control": STUDY / "conjugate-output/validation/split-gain-1024.json",
             "half_rail_schedule_change_only": HERE.parent / "archive/half-rail-controls/matched-forward-cascade.json",
             "half_rail_selected": HERE / "evidence/forward-cascade.json",
             "half_rail_independent": HERE / "evidence/independent-forward.json",
             "half_rail_positive_gain_panel": HERE.parent / "archive/half-rail-controls/gain-trim.json",
             "half_rail_transposed": HERE / "evidence/backward.json"}
    results = {name: readout(p) for name, p in files.items()}
    s = results["half_rail_selected"]
    retention = d["matrix_coupling"] * 10**(-(d["return_db"]+CARDS[d["material"]]["high_db_cm"]*d["matrix_length"]/10)/20)
    lanes, rails = s["rows_per_step"], d["size"]//d["width"]
    results["weight_memory_weak_field"] = {
        "rho": retention, "fraction_of_single_injection_after_8_turns": retention**8,
        "first_lane_fraction_at_end_of_serial_write": retention**(lanes-1),
        "injection_field_coupling": (1-d["matrix_coupling"]**2)**0.5,
    }
    results["independent_writer"] = [
        {"sfg_guides": rails*writers, "total_nonlinear_guides": s["all_nonlinear_guides"]+rails*writers,
         "write_slots": d["size"]//writers, "turns": lanes//writers,
         "write_ns_at_reader_clock": d["size"]//writers*s["slot_ps"]/1000}
        for writers in (1,8,lanes)]
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(compare(), indent=2) + "\n"
    if args.out:
        args.out.write_text(result)
    print(result, end="")
