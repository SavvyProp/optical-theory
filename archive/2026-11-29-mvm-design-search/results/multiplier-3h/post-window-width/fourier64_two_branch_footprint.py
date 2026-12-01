"""Area ledger for the 64 × 64, two-branch Fourier multiplier at 400 Mvector/s.

Run with the repository's scientific Python and redirect stdout to
fourier64-two-branch-footprint.json. Uses the same site reservations as the
eight-branch multiplier, with a freshly scheduled signal and pump circuit.
"""

import json
from math import ceil, isclose
import sys

from fourier64_footprint import GEOMETRIES, GROUP_INDEX, HERE, calendar, floorplan

sys.path.insert(0, str(HERE.parent / "semantic" / "sfg"))
from interleaved_loops import clearance_calendar


def two_branch_calendar():
    n, branches, read_visits = 64, 2, 5
    window_ps, settle_ps, issue_ps = 40., 12., 2500.
    visits = n // branches
    idler_advance = window_ps / n
    guarded_ps = window_ps + (visits - 1) * idler_advance
    core = clearance_calendar(visits, guarded_ps, settle_ps, period=issue_ps)
    terminal = clearance_calendar(read_visits, window_ps, settle_ps, period=issue_ps)
    span = terminal["delay_ps"]
    histories = ceil(span / issue_ps)
    return {
        "width": n, "branches": branches, "issue_ps": issue_ps,
        "vector_rate_per_second": 1e12 / issue_ps,
        "group_index_assumed": GROUP_INDEX, "sfg_lap_ps": core["roundtrip_ps"],
        "dfg_lap_ps": terminal["roundtrip_ps"], "allow_idler_advance_ps": idler_advance,
        "weight_slots_per_branch": visits, "frame_grid_slots": core["grid_slots"],
        "arrival_spacing_ps": core["arrival_separation_ps"], "dfg_first_to_fifth_ps": span,
        "dfg_pump_histories": histories, "dfg_last_to_next_first_ps": histories * issue_ps - span,
        "minimum_issue_ps_from_sfg_occupancy": (visits + 1) * (guarded_ps + settle_ps),
        "internal_wait_excluding_straight_flight_ps": core["delay_ps"] + terminal["delay_ps"],
        "sfg_calendar": core, "dfg_calendar": terminal,
    }


def main():
    timing = two_branch_calendar()
    rows = {name: floorplan(timing, geometry) for name, geometry in GEOMETRIES.items()}
    eight = json.loads((HERE / "fourier64-footprint.json").read_text())
    # Compare count and area per site type, plus the overall routed footprint.
    for name, geometry in GEOMETRIES.items():
        baseline = eight["floorplans"][name]
        current = floorplan(calendar(), geometry)
        for section, count_field in (("devices", "count"), ("passive_delays", "copies")):
            assert current[section].keys() == baseline[section].keys()
            for site, row in current[section].items():
                reference_site = baseline[section][site]
                assert row[count_field] == reference_site[count_field]
                assert isclose(row["all_sites_mm2"], reference_site["all_sites_mm2"], rel_tol=1e-12)
        key = "photonic_allocation_including_bare_gain_dies_mm2"
        assert isclose(current[key], baseline[key], rel_tol=1e-12)
    nominal = rows["nominal"]
    reference = eight["floorplans"]["nominal"]
    total_key = "photonic_allocation_including_bare_gain_dies_mm2"
    common_length = nominal["passive_delays"]["sfg_weight_store"]["passive_mm_each"]
    print(json.dumps({
        "scope": "One forward stage at prepared optical ports. Timed registers, 25% tapped weight stores, five-visit DFG, bare gain dies and routing included. Sources, control electronics and package excluded.",
        "timing": timing, "floorplans": rows,
        "nominal_with_masks_supplied_on_every_visit": {
            "change": "Deliver a fresh working mask to each SFG visit and dump its spent pump. Both SFG triplexer pairs, phase registers and shared DFG tone circuit remain. The monitor/dump allowance covers termination. Local SFG pump recirculation and its energy credit are lost.",
            "floorplan": floorplan(timing, GEOMETRIES["nominal"], resident_weights=False),
        },
        "reference_8_branch": {
            "ledger": "fourier64-footprint.json", "issue_ps": eight["timing"]["issue_ps"],
            "matched_all_historical_geometry_rows": True,
            "nominal_photonic_mm2": reference[total_key],
            "nominal_area_reduction_percent": 100 * (1 - nominal[total_key] / reference[total_key]),
        },
        "weight_store": {
            "passive_common_mm_each_nominal": common_length,
            "propagation_db_m_allowed_for_total_0p1db_before_other_loss": 100 / common_length,
        },
        "assumptions": [
            "Retain the eight-branch component functions in each remaining branch and the same SFG/DFG active footprints. The input coupler and output combiner are allocated one seventh of a seven-coupler tree each.",
            "Two mask loops each store 32 distinct time slots per 2.5 ns issue period. Model counts a common delay once per loop and distinct data/idler returns. Each phase register retains two timed selectors and two optical delay arms.",
            "Geometry sensitivity uses the archived compact, nominal and loose reservations. It does not validate loss, gain, optical precision, electrode speed or foundry routing.",
        ],
    }, indent=2))


if __name__ == "__main__":
    main()
