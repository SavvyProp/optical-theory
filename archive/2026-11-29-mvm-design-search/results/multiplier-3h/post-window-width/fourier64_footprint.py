"""Estimate the projected area of one 64 x 64 Fourier MVM at prepared optical ports.

Run this file with Python 3 and redirect stdout to fourier64-footprint.json.
Inputs are the loaded simulation calendar and editable area allocations below.
All footprints are summed hybrid photonic sites and layout reservations, in mm².
"""

from dataclasses import asdict, dataclass
import json
from math import ceil, pi, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent
CALENDAR_FILE = "tap-system-weights-loss0.1-seed101-n64-coupler0.78-margin0.1-0.16-dfg5-eta0.756-readoutloss0.8.json"
C_MM_PS = 0.299792458
GROUP_INDEX = 2.2
BRANCHES = 8
ISSUE_PS = 1000.


@dataclass
class Geometry:
    nonlinear_length_mm: float
    nonlinear_site_width_mm: float
    gate_length_mm: float
    gate_site_width_mm: float
    delay_track_pitch_mm: float
    delay_inner_radius_mm: float
    soa_site_mm2: float
    complex_trim_site_mm2: float
    wdm_site_mm2: float
    filter_site_mm2: float
    registration_site_mm2: float
    tree_site_mm2: float
    local_coupler_site_mm2: float
    monitor_dump_guard_site_mm2: float
    routing_multiplier: float


GEOMETRIES = {
    "compact": Geometry(3, .15, 2, .16, .008, .12, .50, .40, .12, .25, .07, .25, .010, .60, 1.15),
    "nominal": Geometry(5, .25, 4, .25, .015, .25, .75, 1.0, .35, .75, .18, .60, .035, 1.5, 1.30),
    "loose": Geometry(8, .35, 5, .32, .025, .50, 1.20, 1.8, .80, 1.8, .45, 1.1, .080, 3.0, 1.45),
}


def delay_site(length_mm, pitch_mm, inner_radius_mm):
    """Square enclosure around an annular spiral with pi (Rout²-Rin²) = pitch * length."""
    if length_mm <= 0:
        raise ValueError("Device flight time exhausted a passive delay")
    return 4 * (inner_radius_mm**2 + pitch_mm * length_mm / pi)


def calendar():
    data = json.loads((HERE / CALENDAR_FILE).read_text())
    core = data["core_calendar"]
    terminal = data["terminal_calendar"]
    assert (core["depth"], terminal["depth"]) == (8, 5)
    span = (terminal["depth"] - 1) * terminal["roundtrip_ps"]
    copies = ceil(span / ISSUE_PS)
    return {
        "width": data["n"], "branches": data["k"], "issue_ps": ISSUE_PS,
        "group_index_assumed": GROUP_INDEX, "sfg_lap_ps": core["roundtrip_ps"],
        "dfg_lap_ps": terminal["roundtrip_ps"], "allow_idler_advance_ps": 40 / data["n"],
        "weight_slots_per_branch": core["depth"], "frame_grid_slots": core["grid_slots"],
        "arrival_spacing_ps": core["arrival_separation_ps"],
        "dfg_first_to_fifth_ps": span, "dfg_pump_histories": copies,
        "dfg_last_to_next_first_ps": copies * ISSUE_PS - span,
    }


def floorplan(s, g, *, timed_registers=True, resident_weights=True):
    branches = s["branches"]
    visits = s["weight_slots_per_branch"]
    weight_loops = branches if resident_weights else 0
    if visits * branches != s["width"]:
        raise ValueError("One weight mask per native coordinate is required")
    mm_ps = C_MM_PS / GROUP_INDEX
    # Each signal band has its own gated return. Allow one shared nonlinear body
    # and two gate electrodes traversed per signal path, counted in device area.
    sfg_passive = s["sfg_lap_ps"] * mm_ps - g.nonlinear_length_mm - 2 * g.gate_length_mm
    dfg_passive = s["dfg_lap_ps"] * mm_ps - g.nonlinear_length_mm - 2 * g.gate_length_mm
    # Each weight packet takes one of two short matched arms, then the SAME long
    # delay from recombiner to splitter. 3 mm covers work-arm WDM/filter access
    # in addition to the nonlinear body and the common write/hold gate.
    weight_common = s["issue_ps"] * mm_ps - g.nonlinear_length_mm - 3 - g.gate_length_mm
    # Two pump-select switches flank either a short or a long DFG pump rail;
    # count both delays once, although two interleaved tone packets use them.
    dfg_long = s["dfg_last_to_next_first_ps"] * mm_ps - g.nonlinear_length_mm - 2 * g.gate_length_mm
    legs = [
        ("sfg_native", branches, sfg_passive),
        ("sfg_raw_idler", branches, sfg_passive - mm_ps * s["allow_idler_advance_ps"]),
        ("sfg_weight_store", weight_loops, weight_common),
        ("dfg_idler_and_native", 2, dfg_passive),
        ("dfg_pump_between_encounters", 1, dfg_passive),
        ("dfg_pump_between_vectors", 1, dfg_long),
    ]
    delays = {name: {"copies": n, "passive_mm_each": length,
                     "all_sites_mm2": n * delay_site(length, g.delay_track_pitch_mm, g.delay_inner_radius_mm)}
              for name, n, length in legs}
    register_length = 0.
    if timed_registers:
        # Each switch pair routes the two parts of a packet onto delay legs
        # differing by one complete period. The common electrode traversal is
        # included in the EO site and adds the same latency to every branch.
        offsets_ps = [((i + 1) * visits - 1) * 40 / s["width"] for i in range(branches)]
        arm_lengths = [[t * mm_ps, (t + 40) * mm_ps] for t in offsets_ps]
        register_length = sum(sum(pair) for pair in arm_lengths)
        # The short and long arms are co-routed in one small tile per branch.
        # The shorter legs can be straight. Reserve the same bend/access core
        # as the delay spiral plus a track-length allowance for both legs.
        delays["cyclic_register_arms"] = {
            "copies": branches, "short_long_arm_lengths_by_branch_mm": arm_lengths,
            "offsets_ps": offsets_ps, "differential_ps": 40.,
            "min_wrapped_segment_ps": min(min(t, 40. - t) for t in offsets_ps),
            "all_sites_mm2": branches * 4 * g.delay_inner_radius_mm**2 +
                             4 * g.delay_track_pitch_mm * register_length / pi,
        }
    # Each branch and the shared DFG section use a WDM pair. Each tree uses
    # B-1 binary couplers, priced pro rata to the original seven-coupler site.
    # The local junctions are a tap/recombiner pair per SFG and the DFG fill.
    # Each bypass requires a scalar gain/phase setting programmable by slot;
    # its EO control site is in addition to its booster die.
    sites = [
        ("ppln", branches + 1, g.nonlinear_length_mm * g.nonlinear_site_width_mm),
        ("eo_gate_including_guard_and_register_selectors", 4 * branches + weight_loops + 7 + 2 * branches * timed_registers,
         g.gate_length_mm * g.gate_site_width_mm),
        ("gain_die", weight_loops + 1, g.soa_site_mm2),
        ("bypass_complex_trim", weight_loops, g.complex_trim_site_mm2),
        ("triplexer", 2 * (branches + 1), g.wdm_site_mm2),
        ("mode_and_band_filter", weight_loops + 2, g.filter_site_mm2),
        ("carrier_trim" if timed_registers else "unspecified_branch_phase_registration", branches,
         g.registration_site_mm2 / 3 if timed_registers else g.registration_site_mm2),
        ("one_to_eight_tree" if branches == 8 else "input_splitter_and_output_combiner", 2,
         g.tree_site_mm2 * ((branches - 1) / 7)),
        ("local_couplers", 2 * weight_loops + 1, g.local_coupler_site_mm2),
        ("shared_guard_auxiliaries_monitor_taps_and_dumps", 1, g.monitor_dump_guard_site_mm2),
    ]
    devices = {name: {"count": count, "site_mm2_each": area, "all_sites_mm2": count * area}
               for name, count, area in sites}
    devices_total = sum(row["all_sites_mm2"] for row in devices.values())
    delay_area = sum(row["all_sites_mm2"] for row in delays.values())
    total = (devices_total + delay_area) * g.routing_multiplier
    return {
        "assumptions": asdict(g), "passive_delays": delays, "devices": devices,
        "passive_routed_length_mm": sum(n * length for _, n, length in legs) + register_length,
        "long_delay_rail_length_mm": sum(n * length for _, n, length in legs),
        "passive_delay_sites_mm2": delay_area, "device_sites_mm2": devices_total,
        "access_routing_and_separation_mm2": total - devices_total - delay_area,
        "photonic_allocation_including_bare_gain_dies_mm2": total,
        "equivalent_square_side_mm": sqrt(total),
    }


def alternatives(nominal):
    g = GEOMETRIES["nominal"]
    weight = nominal["passive_delays"]["sfg_weight_store"]
    total = nominal["photonic_allocation_including_bare_gain_dies_mm2"]
    base = total - weight["all_sites_mm2"] * g.routing_multiplier
    # Only the long shared leg of each SFG mask loop is moved. For near-glass
    # confinement use ng=1.47 as an assumption for the same group delay.
    relaxed_length = weight["passive_mm_each"] * GROUP_INDEX / 1.47
    pitch, radius = .030, 5.5
    grouped_delay = delay_site(BRANCHES * relaxed_length, pitch, radius)
    individual_delay = BRANCHES * delay_site(relaxed_length, pitch, radius)
    scalar_loss_db_per_m = 2.0
    driver = 1.71 * 1.35
    return {
        "near_visible_large_bend_radius_sensitivity": {
            "change": "Move only eight long 860 nm common delay legs to weakly confined routing. Keep separate-band inner loops on the compact active stack.",
            "inner_radius_mm": radius, "pitch_mm": pitch, "group_index": 1.47,
            "passive_length_per_weight_delay_mm": relaxed_length,
            "independent_spiral_tiles_photonic_mm2": base + individual_delay * g.routing_multiplier,
            "co_wound_eight_parallel_tracks_one_tile_photonic_mm2": base + grouped_delay * g.routing_multiplier,
            "co_wound_condition": "One large annular tile with separate buses, matched optical lengths, suitable crossings and sufficiently low coupling between tracks.",
            "reference_propagation_db_for_same_length_at_802nm_2db_m": relaxed_length * scalar_loss_db_per_m / 1000,
            "max_propagation_db_m_for_full_0p1db_no_other_loss": .1 * 1000 / relaxed_length,
        },
        "off_chip_common_weight_delays": {
            "on_chip_nominal_mm2_before_fiber_interfaces": base,
            "fiber_group_index_assumed": 1.47, "fiber_lengths_m_each_before_interface_flight": relaxed_length/1000,
            "total_fiber_m": BRANCHES * relaxed_length/1000, "fiber_chip_transitions": 2 * BRANCHES,
            "joint_mandrel_radius_mm_example": 15, "bare_mandrel_bounding_square_mm2_example": 30*30,
            "per_facet_allowance_db_if_full_0p1db_spent_on_two_facets": .05,
            "scope": "Eight lengths wound together on one illustrative mandrel. Optical I/O array, attach, phase stabilization, board and full package add area/loss.",
        },
        "electronics_area_sensitivity": {
            "driver_die_proxy_mm2": driver,
            "switch_driver_count_if_one_per_function": 63,
            "switch_driver_die_area_mm2": 63 * driver,
            "with_two_extra_fast_electrodes_per_bypass_driver_die_area_mm2": 79 * driver,
            "nominal_optical_plus_63_driver_dies_mm2": total + 63 * driver,
            "nominal_optical_plus_79_driver_dies_mm2": total + 79 * driver,
            "driver_constraint": "Illustrative side-by-side die sum. Shared clocks or drivers change electronics topology. The reference driver dissipates 1.05 W at 8 Vpp, far outside this MVM energy budget.",
        },
    }


def main():
    s = calendar()
    rows = {name: floorplan(s, g) for name, g in GEOMETRIES.items()}
    print(json.dumps({
        "scope": "One forward 64x64 stage, 1 Gvector/s, eight SFG weight stores implemented as time-multiplexed 8-packet loops and one five-encounter DFG. Geometry-only engineering reservations; assembled loss and conversion are independent tests.",
        "calendar_file": CALENDAR_FILE, "timing": s, "floorplans": rows,
        "nominal_alternative_using_unspecified_phase_register_sites": floorplan(
            s, GEOMETRIES["nominal"], timed_registers=False),
        "variants": alternatives(rows["nominal"]),
        "assumptions": [
            "All path lengths are group-delay equivalents. Subtract gate and nonlinear flight once per path; WDM/filter flight is conservatively left in most return reservations.",
            "Routing multiplier includes local equalization/access tracks, common-waveguide segments, guard delay (40 ps), short work/bypass path balancing and crossover/monitor access. Timed cyclic registers include two explicit selectors and two delay arms per branch plus a small carrier-trim site (0.060 mm² nominal). The 0.625 ps smallest wrapped segment and 1.5 ps guard edge require separate ultrafast performance and energy validation.",
            "Surrounding area and device performance can depend strongly on the foundry process. The low/high values are coupled design scenarios and are not a statistical confidence interval.",
            "Footprint ends at prepared optical inputs. It excludes optical comb sources, digital Fourier compiler, full matrix shaper, amplifier bias, feedback and RF electronics, thermal control, packaging and fiber arrays. Two cascaded MVM stages need twice the stage hardware unless shared in time at reduced throughput.",
        ],
        "primary_source_geometry_proxies": {
            "PPLN_active_length": "https://doi.org/10.1515/nanoph-2025-0359",
            "TFLN_4mm_gate_electrode": "https://doi.org/10.1002/qute.202300195",
            "telecom_SiN_delay_density": "https://doi.org/10.1038/s41467-021-21973-z",
            "near_visible_loss_and_bend_radius": "https://doi.org/10.1364/OE.448938",
            "telecom_gain_die_footprint": "https://mrp.seminex.com/PI_Sheet.aspx?seminex_part_pk=2229",
            "driver_die_and_power": "https://www.analog.com/en/products/hmc1051.html",
        },
    }, indent=2))


if __name__ == "__main__":
    main()
