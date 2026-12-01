"""Occupied trainable optical area, external deskew and peak powers for a completed eight-rail read.

Run with the same Python environment as replay.py. The estimate assumes the two
locals in a guide receive RF from groups with identical partner order. A single
adjustable input delay offsets that guide before read-in and a complementary
output delay aligns its contribution to the row star. Both circulating arms
stay at their own fixed lap periods. The mode-specific nonlinear-guide lengths
are credited against the native delay spirals.
"""
import argparse
from dataclasses import replace
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import floor, fsum, isclose
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from rf_schedule import grouped_deskew, separate_return_drive
from native_route import native_flight, return_loss_budget, ROUTES

HERE = Path(__file__).resolve().parent
TRAINING = HERE.parent / "2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation"
RAILS, GUIDES, WIDTH = 8, 128, 1024
READ_CLOCK_PS = 200.
PACKING = .80
TAPER_SITE_MM2 = .023  # stationary_material.price, per passive width transition
MODES = ("signal", "partial")


@lru_cache(maxsize=1)
def _archive():
    # The upstream module also uses the filename area.py.
    spec = spec_from_file_location("eight_rail_archived_sites", TRAINING / "area.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=128)
def _layout(rf_mm, row_mm, input_mm, guide_mm, independent):
    a = _archive()
    row_opa = replace(a.RESTORER, length_mm=row_mm)
    with patch.object(a, "FAST_MM", rf_mm), patch.object(a, "RESTORER", row_opa):
        trainable = a.area(RAILS, 4., READ_CLOCK_PS, write=True, guide_mm=guide_mm,
                           independent_delays=independent)
        if not trainable["feasible_length"]:
            raise ValueError("Optics exceed the native lap timing budget.")
        sites = dict(trainable["sites_mm2"])
        if input_mm:
            geo, _ = a.prior(RAILS, READ_CLOCK_PS)
            input_opa = replace(row_opa, length_mm=input_mm)
            extra = a.audit(geo, input_opa, None)["restoration_components_mm2"].copy()
            del extra["removed_terminal_gain"]  # The input OPA removes no existing device.
            sites.update({f"input_opa_{name}": value for name, value in extra.items()})
    return sites, trainable["counts"]


def _single_parity_layout(base, counts, balanced):
    """Keep the parity interleavers and all eight rail circuits, with explicit input fanouts."""
    a = _archive()
    sites = base.copy()
    for name in ("nonlinear_guides", "pump_add_drop_structures", "group_and_carrier_phase_trim",
                 "external_pump_landings", "mode_add_drop_couplers",
                 "native_load_and_release_MZIs", "extra_partial_phase_trim", "partial_or_error_selectors",
                 "pump_read_or_write_selectors", "extra_write_pump_landings"):
        sites[name] /= 2
    for name in ("native_output_star", "phase_match_output_sum", "error_fanout_directional_couplers"):
        sites[name] *= 7 / 15  # Each of eight rows now has 8 leaves and 7 binary joins.
    for name in ("bank_fanout_corridors", "error_bus_access", "write_landing_fanout"):
        sites[name] *= (.1 + .015 * 8) / (.1 + .015 * 16)
    # Eight 1:8 trees use only even AWGR outputs, whereas sixteen 1:4 trees
    # connect all parity outputs to four cells each. Both use eight guides per
    # input rail. The balanced trees can share a common routing clearance.
    sites["input_bank_fanout"] = RAILS * (2 * 3 if balanced else 7) * a.SPLITTER
    dumps = 0 if balanced else RAILS
    sites["discarded_odd_parity_landings"] = dumps * a.LANDING
    counts = counts.copy()
    for name in ("matrix_DFG_SFG_guides", "matrix_pump_add_drop", "matrix_native_mode_couplers",
                 "native_load_release_MZIs", "partial_or_error_MZIs", "pump_read_or_write_MZIs",
                 "optional_loop_SOAs", "native_loops"):
        counts[name] //= 2
    counts.update(output_sum_2_to_1=RAILS * 7, error_fanout_1_to_2=RAILS * 7,
                  edge_ports=3 * (GUIDES // 2) + 4 * RAILS, discarded_odd_parity_edge_ports=dumps,
                  input_fanout_trees=2 * RAILS if balanced else RAILS, fanout_leaves_per_tree=4 if balanced else 8,
                  offchip_matrix_weight_banks=GUIDES // 2)
    return sites, counts


def optical_peaks(record):
    """Worst modeled occupied guide peak, by physical component; watts at its guide input."""
    per_stage = []
    for stage in record["stages"]:
        raw = stage["raw_meter"]
        cold = raw.get("programmed_matrix_cold_peak_pump_w")
        if cold is None and "peak_compiled_pump_field_before_trim" in raw:
            drive = raw["peak_compiled_pump_field_before_trim"]*10**(record["settings"]["mask_db"]/20)
            cold = drive**2 / (raw["coupling_per_pj"] * 1000/24)
        actual = raw.get("max_guide_pump_w_by_vector")
        meter=dict(matrix_cold_per_guide_w=cold,
                   matrix_peak_sampled_all_reads_w=max(actual) if actual else None,
                   input_opa_cold_per_guide_w=raw.get("input_cold_peak_pump_w"),
                   row_opa_cold_per_guide_w=raw.get("row_cold_peak_pump_w"))
        # pJ/ns gives mW. Guided throughput includes recovered photons on every
        # use. Absorption per visit is a different quantity.
        issue_ns = record.get("issue_ns")
        if issue_ns is not None:
            if raw.get("weight_incident_optical_pj"):
                guided = fmean(raw["weight_incident_optical_pj"])/issue_ns/1000.
                meter.update(matrix_incident_average_w_summed_over_guides=guided,
                             matrix_incident_mean_w_per_guide=guided/record.get("number_of_matrix_guides",GUIDES))
            for port in ("input","row"):
                trace = raw.get(port+"_reservoir_trace")
                if trace:
                    meter[port+"_opa_incident_mean_w_per_guide"] = fmean(
                            t["incident_optical_pj_per_rail"] for t in trace)/issue_ns/1000.
        per_stage.append(meter)
    return per_stage


def area_for_record(record, *, compensator_beta2_ps2_km=None, error_through_release=None, error_feed_extra_mm=0.):
    """Return packed and independent-spool estimates for the actual device lengths and RF drive.

    If compensation was enabled, assign one inverse-dispersion segment and two
    transitions to each affected native arm. With an assumed signed compensator
    beta2, its size and flight are explicit. Otherwise reserve the existing
    adjustable return and report which effective beta2 it must supply.
    """
    if record.get("status") != "ok":
        raise ValueError("An accepted physical replay is required.")
    if error_through_release is None:
        error_through_release=record.get("error_through_release",record["settings"].get("error_through_release",False))
    if record.get("temporal_proxy"):
        raise ValueError("The temporal two-slot screen needs its own local pump loops and exchange-switch area.")
    if record.get("two_vectors_per_issue"):
        return _two_lane_area(record, compensator_beta2_ps2_km,error_through_release,error_feed_extra_mm)
    if record.get("serial_pump"):
        raise ValueError("Serial input/row OPA pumping needs its own on-chip links and injection-port inventory.")
    s = record["settings"]
    g, length = s["ng_signal"], s["length_mm"]
    n = WIDTH
    issue_ns = record["issue_ns"]
    tops = 2 * n**2 / (issue_ns * 1000.)
    if not isclose(record["rate_TOPS"], tops):
        raise ValueError("Issue rate and useful throughput do not agree.")
    a = _archive()
    if error_feed_extra_mm<0 or (error_feed_extra_mm and not error_through_release):
        raise ValueError("Additional error feed length requires a fourth-port return.")
    frame_mm = 0. if error_through_release else 4.
    flight = native_flight(s["rf_mm"], length, g, s["ng_partial"], frame_selector_mm=frame_mm)
    single = bool(record.get("single_parity"))
    balanced = bool(record.get("balanced_parity"))
    if balanced and not single:
        raise ValueError("Balanced retained parities require a single matrix guide per block.")
    guides = GUIDES // 2 if single else GUIDES
    if single:
        if record.get("number_of_matrix_guides") != guides or record.get("readout_star_ports") != RAILS:
            raise ValueError("Single-parity area requires 64 retained guides and eight ports per output star.")
        if record["rf_driver"].get("actuated_matrix_guides") != guides:
            raise ValueError("Single-parity area requires the 64-guide native RF schedule.")
        q = dict(record["rf_driver"], **grouped_deskew(guides, s["rf_mm"], s["rf_group"]))
    else:
        q = separate_return_drive(record["rf_driver"], s["rf_mm"], s["rf_group"])
    comp = s.get("native_gdd_compensation", 0.)
    # Beta2 is in ps²/km. Lengths in mm require a factor of 10^-6.
    required = {mode: -comp*length*s.get(key, 0.)/1e6 for mode, key in
                zip(MODES, ("beta2_signal_ps2_km", "beta2_idler_ps2_km"))}
    compensation = {}
    for mode in MODES:
        target = required[mode]
        if not target:
            continue
        available = flight[mode]
        if available <= 0:
            raise ValueError("No native path remains for requested GDD compensation.")
        data = dict(target_ps2_per_lap=target, available_mm=available,
                    beta2_if_whole_spool_ps2_km=target*1e6/available, taper_count=2*guides)
        if compensator_beta2_ps2_km is not None:
            if not compensator_beta2_ps2_km:
                raise ValueError("Compensating beta2 must be nonzero.")
            use_mm = target*1e6/compensator_beta2_ps2_km
            if not 0 < use_mm <= available:
                raise ValueError("Specified dispersion section has the wrong sign or cannot fit in the return.")
            data.update(segment_mm=use_mm, assumed_compensator_beta2_ps2_km=compensator_beta2_ps2_km)
        compensation[mode] = data

    cases = {}
    extra_input_mm = s["input_mm"] if s["input_db"] else 0.
    for label, independent in (("packed", False), ("individual_native_spools", True)):
        base, counts = _layout(s["rf_mm"], s["row_mm"], extra_input_mm, length, independent)
        sites = base.copy()
        if single:
            sites, counts = _single_parity_layout(sites, counts, balanced)
        if error_through_release:
            # g moves from its current frame-held selector to the spare input
            # on the existing release MZI. Common row fanout and frame pump
            # selectors remain, including the saved-X and high-band ports.
            del sites["partial_or_error_selectors"]
            sites["fourth_port_additional_g_routes"] = guides*error_feed_extra_mm*.10
        for mode, site, budget in (("signal", "input_return_delays", flight["signal"]),
                                    ("partial", "partial_return_delays", flight["partial"])):
            sites[site] = guides * a.bundle_area(budget, 1) if independent else a.bundle_area(budget, guides)
        # One RF deskew chain before the input guard, one across the local bank,
        # and one at the row shutter. External waveguides only, including pre
        # and complementary post delays. The local offset is common to both
        # gates of a guide; pump slots in fiber follow that same offset.
        sites["external_fast_gate_deskew"] = q["deskew_area_mm2"]
        if compensation:
            sites["native_return_shape_transitions"] = sum(d["taper_count"] for d in compensation.values()) * TAPER_SITE_MM2
        occupied = fsum(sites.values())
        cases[label] = dict(occupied_mm2=occupied, useful_TOPS_per_mm2=tops/occupied,
                            native_coefficients_per_mm2=n**2/occupied, sites_mm2=sites)
    planning_area = cases["individual_native_spools"]["occupied_mm2"]/PACKING
    counts = dict(counts, additional_input_opa_guides=RAILS if extra_input_mm else 0,
                  rf_terminations=q["rf_driver_channels"], fast_exchange_electrode_sites=q["physical_fast_electrodes"],
                  added_input_opa_pump_edge_ports=2*RAILS if extra_input_mm else 0,
                  total_high_band_and_replay_edge_ports=counts["edge_ports"]+(2*RAILS if extra_input_mm else 0))
    if error_through_release:
        counts["partial_or_error_MZIs"] = 0
        counts["g_feeds_on_release_MZI_spare_inputs"] = guides
    if single:
        counts["total_edge_ports_including_odd_terminations"] = (counts["total_high_band_and_replay_edge_ports"] +
                                                             counts["discarded_odd_parity_edge_ports"])
    packed = cases["packed"]["occupied_mm2"]
    budgets = {str(b): dict(complete_replicas=floor(b/packed), useful_installed_TOPS=tops*floor(b/packed),
                            maximum_native_dimension_if_this_design_fits=n if b>=packed else 0)
               for b in (50, 100, 1600)}
    # joint_replay.py replaces the original lumped return with native spiral
    # attenuation, through loss and electrode propagation. Any excess losses
    # already selected for a frame switch or GDD transition still apply.
    old_lap_db = .15 + (s["rf_mm"] - 1.9) * .15 / 10
    paths = {}
    for alpha in (.035, .15):
        lap = {mode: .10 + s["rf_mm"]*.15/10 + flight[mode]*alpha/10 for mode in MODES}
        paths[str(alpha)] = dict(passive_spool_db_cm=alpha, fixed_through_db=.10,
                                 electrode_db_cm=.15, proposed_native_routing_lap_db=lap,
                                 adjustment_to_original_lap_db={mode: lap[mode]-old_lap_db for mode in MODES})
    complete_routes = {name: return_loss_budget(s["rf_mm"],length,g,s["ng_partial"],
                      prior_extra_native_db=s.get("extra_native_return_db",0.),
                      prior_extra_signal_db=s.get("extra_signal_return_db",0.),
                      prior_extra_partial_db=s.get("extra_partial_return_db",0.),
                      **(dict(opts,frame_selector_mm=0.,frame_selector_total_db=0.) if error_through_release else opts))
                       for name,opts in ROUTES.items()}
    operation_scope=("Forward single-parity array, with possible native write selectors reserved; "
                     "reverse transfer and stored weight updates require optical qualification. " if single else
                     "Trainable selector layout with a forward-read optical replay. ")
    return dict(single_parity=single, balanced_parity=balanced, native_shape=[n,n], useful_real_MACs_per_vector=n**2, vectors_per_second=1e9/issue_ns,
                extra_mm2_if_balanced_input_trees_use_independent_corridors=RAILS*1.5*.1 if balanced else 0.,
                issue_ns=issue_ns, useful_TOPS=tops, cases=cases, independent_at_80pct_fill_mm2=planning_area,
                planning_useful_TOPS_per_mm2=tops/planning_area, counts=counts, native_free_flight_mm=flight,
                error_on_release_fourth_port=error_through_release, error_feed_extra_mm_per_guide=error_feed_extra_mm,
                compensation_sections=compensation, native_route_sensitivities=paths, historical_routing_lap_db=old_lap_db,
                installed_by_budget_mm2=budgets, component_return_loss_scenarios=complete_routes, active_native_route_budget=record.get("native_route_budget"), peak_pump_w=optical_peaks(record),
                rf_deskew=dict(area_mm2=q["deskew_area_mm2"], total_delay_length_mm=q["deskew_optical_length_total_mm"],
                               extra_length_per_path_mm=q["longest_data_extra_mm"],
                               one_time_native_excess_db=q["extra_port_loss_db"], added_latency_ps=q["added_latency_ps"],
                               extra_db_per_recirculation=0., arm_pairing=q["deskew_routing"]),
                scope=operation_scope+"Occupied optical sites with external fiber storage, matched RF grouping and fiber pump timing. An engineered compensation segment occupies existing delay length at n_g=2.2 and equal routing pitch. Pad ring, package, RF distribution and closed PDK routing are outside the area estimate.")


def _two_lane_area(record, compensator_beta2_ps2_km, error_through_release, error_feed_extra_mm):
    """Two co-tiled, same-W engines sharing each weight pump across adjacent guides."""
    guides = GUIDES // 2 if record.get("single_parity") else GUIDES
    if record.get("number_of_matrix_guides",2*guides)!=2*guides:
        raise ValueError("Two spatial arrays require two copies of the retained guides.")
    first = dict(record, two_vectors_per_issue=False, number_of_matrix_guides=guides,
                 rf_driver=record.get("single_lane_rf_driver",record["rf_driver"]),rate_TOPS=record["rate_TOPS"]/2,
                 stages=[dict(raw_meter=s["lane_meters"][0]) for s in record["stages"]])
    result = area_for_record(first, compensator_beta2_ps2_km=compensator_beta2_ps2_km,
                             error_through_release=error_through_release,error_feed_extra_mm=error_feed_extra_mm)
    # Two native engines operate simultaneously at a fixed issue interval.
    # A short co-tiled high-band route replaces the first lane's read egress
    # and the second lane's read ingress. Both sets of write lands are kept.
    tops = record["rate_TOPS"]
    link = record["pair"]
    nlinks = 0 if link.get("independent_returns") else guides
    links = nlinks * 2.5 * .11
    removed = 2*nlinks*.0381
    trim_count=nlinks if (link.get("register_static_path") or link.get("per_guide_phase_trim") or
                          link.get("trim_hold_mw_per_site",0.)>0) else 0
    dump_site=link.get("additional_native_dump_allowance_mm2_per_site",0.)
    if dump_site<0: raise ValueError("Additional interlane termination area must be nonnegative.")
    calibration=record.get("matrix_calibration")
    sustained=calibration["sustained_rate_TOPS"] if calibration else tops
    fiber_banks = 2*guides - nlinks
    if record.get("external_weight_banks",fiber_banks)!=fiber_banks:
        raise ValueError("Spatial lane layout disagrees with the stated number of external weight banks.")
    for case in result["cases"].values():
        sites = {name: 2*value for name, value in case["sites_mm2"].items()}
        sites["external_pump_landings"] -= removed
        sites["high_band_interlane_links"] = links
        if trim_count: sites["high_band_interlane_phase_trims"]=trim_count*.06
        if dump_site: sites["extra_native_dumps_at_interlane_links"]=nlinks*dump_site
        area = fsum(sites.values())
        case.update(occupied_mm2=area, useful_TOPS_per_mm2=tops/area,
                    sustained_TOPS_per_mm2=sustained/area,native_coefficients_per_mm2=WIDTH**2/area, sites_mm2=sites)
    packed = result["cases"]["packed"]["occupied_mm2"]
    planning = result["cases"]["individual_native_spools"]["occupied_mm2"]/PACKING
    result["counts"] = {k: v if k=="fanout_leaves_per_tree" else 2*v for k,v in result["counts"].items()}
    for key in ("edge_ports","total_high_band_and_replay_edge_ports","total_edge_ports_including_odd_terminations"):
        if key in result["counts"]: result["counts"][key] -= 2*nlinks
    result["counts"].update(high_band_interlane_links=nlinks, offchip_weight_fiber_loops=fiber_banks,
                            installed_interlane_phase_trims=trim_count,extra_interlane_native_dumps=nlinks if dump_site else 0)
    if "offchip_matrix_weight_banks" in result["counts"]:
        result["counts"]["offchip_matrix_weight_banks"]=fiber_banks
    result.update(vectors_per_second=2e9/record["issue_ns"], useful_TOPS=tops,sustained_useful_TOPS=sustained,
                  sustained_vectors_per_second=sustained*1e12/(2*WIDTH**2),matrix_calibration=calibration,
                  independent_at_80pct_fill_mm2=planning, planning_useful_TOPS_per_mm2=tops/planning,
                  macs_per_issue=2*WIDTH**2,
                  extra_mm2_if_balanced_input_trees_use_independent_corridors=2*result["extra_mm2_if_balanced_input_trees_use_independent_corridors"],
                  fixed_area_matrix_scope="Two independent vectors processed with the same 1024-square matrix.",
                  two_lane_link=dict(count=nlinks,length_mm_each=2.5,width_mm_each=.11,removed_read_lands=2*nlinks,
                                     installed_link_tuners=trim_count,installed_tuner_mm2=.06*trim_count,
                                     optional_added_link_tuners=nlinks-trim_count,optional_tuner_increment_mm2=.06*(nlinks-trim_count),
                                     extra_native_dump_allowance_mm2_per_site=dump_site,
                                     extra_mm2_if_each_link_is_3mm=nlinks*.5*.11))
    for b in result["installed_by_budget_mm2"]:
        n = floor(float(b)/packed)
        result["installed_by_budget_mm2"][b] = dict(complete_replicas=n,useful_installed_TOPS=n*tops,sustained_installed_TOPS=n*sustained,
                                                   maximum_native_dimension_if_this_design_fits=WIDTH if n else 0)
    for key in ("area_mm2","total_delay_length_mm"):
        result["rf_deskew"][key] *= 2
    for v in result["compensation_sections"].values():
        v["taper_count"] *= 2
    peaks = []
    for stage in record["stages"]:
        peaks.append([optical_peaks(dict(settings=record["settings"], issue_ns=record["issue_ns"], number_of_matrix_guides=guides,stages=[dict(raw_meter=m)]))[0]
                      for m in stage["lane_meters"]])
    result["peak_pump_w_by_stage_and_lane"] = peaks
    del result["peak_pump_w"]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--compensator-beta2-ps2-km", type=float)
    parser.add_argument("--error-on-release-port", action="store_true", default=None)
    parser.add_argument("--error-feed-extra-mm", type=float,default=0.)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    panel = area_for_record(json.loads(args.raw.read_text()), compensator_beta2_ps2_km=args.compensator_beta2_ps2_km,
                            error_through_release=args.error_on_release_port, error_feed_extra_mm=args.error_feed_extra_mm)
    encoded = json.dumps(panel, indent=2, allow_nan=False)+"\n"
    if args.out:
        args.out.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
