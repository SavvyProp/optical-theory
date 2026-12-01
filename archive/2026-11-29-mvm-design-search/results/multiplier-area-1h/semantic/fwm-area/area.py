"""Active, passive and routing reservations for the serial DFG comparator and FWM control."""

import json
from math import ceil, log2, pi
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
PRIOR = ROOT / "results/multiplier-3h"
sys.path.insert(0, str(ROOT / "models"))
sys.path.insert(0, str(PRIOR / "post-window-width"))
from fourier64_footprint import C_MM_PS, GEOMETRIES, GROUP_INDEX, delay_site
from multiplier_area import assess_floorplan


def selector_stride(n,stride_factor=1):
    # A binary interferometer rejects all other differences modulo this power
    # of two. Unused internal slots are guards for arbitrary native widths.
    if n<=0 or stride_factor<=0 or stride_factor & (stride_factor-1):
        raise ValueError("Positive width and a power-of-two guard multiplier are required")
    return stride_factor*(1<<(n-1).bit_length())


def row_layout(n, columns, slot_ps=320.0, pitch=25.0, geometry="nominal", packed_rows=1,stride_factor=1, resident_matrix_train=False, shared_pump_path=True, amplifier_parallelism=1, output_guard_center=1., passive_accumulator=False):
    """One spatial lane; K independent vectors circulate in two common queues."""
    g = GEOMETRIES[geometry]
    mm_ps = C_MM_PS / GROUP_INDEX
    period = 1000.0 / pitch
    if slot_ps < 4 * period + 24:
        raise ValueError("The two-period weights and one-period tag need separate switch windows")
    if n % packed_rows:
        raise ValueError("The packed width must divide the number of matrix rows")
    stages = ceil(log2(selector_stride(n,stride_factor)))
    resident = int(columns > 1)
    signal_slots = 1 if resident_matrix_train else columns
    pump_slots = n // packed_rows if resident_matrix_train else 1
    merge = int(resident_matrix_train and shared_pump_path and resident)
    if amplifier_parallelism < 1 or amplifier_parallelism & (amplifier_parallelism-1):
        raise ValueError("Use a positive binary fanout for each gain bank")
    gain_banks=2 if passive_accumulator else 3
    # Both 5 mm devices are single-pass waveguides; all visits reuse those same sections.
    # First row starts with a two-period guard. A same-band input switch directs the
    # later tag into DFG2. The matched idler filter's output is gated to one period.
    # x load and tap, guard mux, tag demux, idler accept, accumulator add and drop.
    devices = {
        "DFG_waveguides": (2, g.nonlinear_length_mm * g.nonlinear_site_width_mm),
        "EO_switches_including_variable_input_tap": (7 + 2 * resident + 2 * merge, g.gate_length_mm * g.gate_site_width_mm),
        "triplexer": (4, g.wdm_site_mm2),
        "native_and_returned_pump_band_filters": (1 + 2 * resident, g.filter_site_mm2),
        "gain_die_for_input_queue_read_queue_and_final_native": (gain_banks*amplifier_parallelism, g.soa_site_mm2),
        "balanced_input_splitters_and_output_combiners_on_gain_banks": (2*gain_banks*(amplifier_parallelism-1), g.local_coupler_site_mm2),
        "relative_phase_trims_on_parallel_gain_banks": (gain_banks*(amplifier_parallelism-1), g.registration_site_mm2),
        "loop_scalar_gain_phase_trim": (2, g.complex_trim_site_mm2),
        "seed_couplers_and_input_guard_splitter": (1 + 2 * resident, g.local_coupler_site_mm2),
        "idler_selector_directional_couplers": (2 * stages, g.local_coupler_site_mm2),
        "idler_selector_carrier_trims": (stages, g.registration_site_mm2 / 3),
        "monitor_access_dumps": (1, g.monitor_dump_guard_site_mm2),
    }
    if not 0<output_guard_center<=1:raise ValueError("Invalid center path field fraction")
    if output_guard_center<1:
        devices["passive_three_path_output_splitter_and_combiner"]=(4,g.local_coupler_site_mm2)
        devices["guard_path_carrier_phase_trim"]=(2,g.registration_site_mm2)
    devices = {name: dict(count=k, site_mm2_each=area, all_sites_mm2=k*area)
               for name, (k, area) in devices.items()}
    # Reserve full group-delay-equivalent length on published SiN pitch for
    # the short copy and inter-guide optical handoff. Subtract only explicit
    # gate/guide flight for each long loop. Each queue uses one multi-packet route.
    timed = {
        "native_input_guard_copy": (1, period * mm_ps),
        "intermediate_idler_to_later_address_tag": (1, 0.5 * slot_ps * mm_ps),
        "circulating_input_queue": (1, signal_slots * slot_ps * mm_ps - 2 * g.gate_length_mm),
        "native_accumulator_queue": (1, signal_slots * slot_ps * mm_ps - 2*g.gate_length_mm - g.nonlinear_length_mm),
        "resident_weight_and_tag_returns": (2 * resident-merge, pump_slots*slot_ps*mm_ps - g.gate_length_mm - g.nonlinear_length_mm),
    }
    if output_guard_center<1:
        timed["one_period_output_guard_arm"]=(1,period*mm_ps)
        timed["two_period_output_guard_arm"]=(1,2*period*mm_ps)
    delays = {name: dict(copies=k, passive_mm_each=length,
                         all_sites_mm2=k*delay_site(length,g.delay_track_pitch_mm,g.delay_inner_radius_mm))
              for name,(k,length) in timed.items()}
    # Separate MZIs have geometrically diminishing arm mismatches. Reserve a
    # bend/access core plus the entire extra length for EACH selector, not a
    # single site regardless of N. Through-arm layout is in routing/clearance.
    filter_lengths = [period * mm_ps / 2**d for d in range(1, stages+1)]
    delays["individual_selector_differential_arms"] = dict(
        lengths_mm=filter_lengths, all_sites_mm2=sum(delay_site(length,g.delay_track_pitch_mm,g.delay_inner_radius_mm)
                                                      for length in filter_lengths))
    ds = sum(row["all_sites_mm2"] for row in devices.values())
    ps = sum(row["all_sites_mm2"] for row in delays.values())
    area = (ds+ps)*g.routing_multiplier
    ledger = dict(devices=devices, passive_delays=delays, device_sites_mm2=ds,
                  passive_delay_sites_mm2=ps, access_routing_and_separation_mm2=area-ds-ps,
                  photonic_allocation_including_bare_gain_dies_mm2=area)
    return dict(width=n, shared_columns=columns, packed_rows=packed_rows, unique_photonic_lane_count=1,
                gain_dies_per_bank=amplifier_parallelism,slot_ps=slot_ps, data_and_accumulator_roundtrip_ps=slot_ps*signal_slots,
                pump_return_ps=pump_slots*slot_ps if resident else None, resident_matrix_train=resident_matrix_train,
                one_time_multiplexed_weight_and_tag_return=bool(merge),
                packet_limited_rate_Mvector_s=packed_rows*1e6/(n*slot_ps),
                pulse_schedule=("One complete vector every (N/m) physical slots with W train revisited" if resident_matrix_train
                                else "K native inputs arrive on consecutive slots once per complete K-column batch"),
                per_column_latency_ns=(n//packed_rows-1)*signal_slots*slot_ps/1000 + 0.5*slot_ps/1000,
                footprint=ledger, **assess_floorplan(ledger))


def original_fwm():
    # K-1 extra slots are additional parking time after each main nonlinear slot.
    # Allocate one shared queue waveguide per retained rail, not one coil per pulse.
    h = PRIOR / "semantic/hankel"
    energy = json.loads((h/"proposal-074.json").read_text())["rows"]
    prior = json.loads((h/"proposal-066.json").read_text())["rows"]
    rows = []
    for rate in (1/(64*.320), .25, 1.0):
        for k in (1, 12):
            lanes = ceil(64*.320*rate-1e-12)
            rail_length = (k-1)*320*C_MM_PS/GROUP_INDEX
            rail_area = 0 if k == 1 else 3*lanes*delay_site(rail_length,.015,.25)
            measured = [r for r in energy if r["width"]==64 and r["matrix_kind"] != "wide_spectrum"]
            solo = next(r for r in prior if r["width"]==64 and r["columns"] == 1)
            e = ([r["source_fresh_pumps_and_queue_fj_mac"] for r in measured] if k > 1
                 else [solo["fresh_amortized_fj_mac"]])
            error = ([r["noiseless_input_tasks"]["eight_uniform"]["relative_plus_gain"] for r in measured]
                     if k > 1 else [solo["pair_total_proxy"]])
            rows.append(dict(width=64, columns=k, vector_rate_Gvec_s=rate, lanes=lanes,
                             sign_managed_FWM_sections=3*lanes, queue_passive_mm_per_rail=rail_length,
                             conditional_queue_sites_only_mm2=rail_area, full_area_mm2=None,
                             documented_spectral_reversal_paths=64*lanes,
                             energy_fj_mac_range=[min(e),max(e)], two_stage_rms_range=[min(error),max(error)],
                             evidence="proposal-066 / proposal-074 / proposal-075",
                             areas_missing="Wavelength reversal, Walsh masks, pumps, filters, amplifiers, routing and interfaces",
                             scaling_eligibility="Explicit wavelength reversal uses N paths per lane; violates sublinear rule"))
    return rows


if __name__ == "__main__":
    data = dict(
        construction="Two programmable difference-frequency encounters per independent row; a static logarithmic delayed interferometer tree selects only the scalar idler, followed by native-frequency-addressed DFG accumulation.",
        area_boundary="One complete optical stage at its native and packed external-weight ports, including bare gain dies, filters, delays, interconnect and clearance. External sources, thermal/RF drivers and packaging are outside.",
        geometry_source="results/multiplier-3h/post-window-width/fourier64_footprint.py; hypothetical 0.35 mm² triplexer, 1 mm² EO gate, 5 mm nonlinear section, 30% nominal routing clearance.",
        physical_limit="Area is a geometry reservation. The six-field FWM control needs opposite-sign nonlinear interactions, while the DFG proposal needs phase matching, finite-pulse row rejection and a signal/noise budget.",
        folded_fwm=original_fwm(),
        dfg=[row_layout(n,k,geometry=s,packed_rows=m) | {"geometry":s} for n in (32,64,128)
             for k in (1,4,8,12) for s in ("compact","nominal","loose") for m in (1,4)
             if n*m<=256],
    )
    (HERE/"geometries.json").write_text(json.dumps(data,indent=2)+"\n")
