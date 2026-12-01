"""Occupied-area allocation for the circuits exercised by the loaded replay."""
from fractions import Fraction
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eight-rail-dot-1h/layout"))
from input_replay import evaluate as replay_input
from mux import C_MM_PS, NG, T_PS, topology
from routing import CARDS
from schedule import plan


def occupied(record, allocation):
    a = CARDS[allocation]
    spec = record["spec"]
    settings = record["archive_settings"]
    length = settings["length"]
    fold = 128 // spec["m"]
    sections = record["matrix_guides"]
    computed_input = record["input_plan"]
    if computed_input["allocation"] == allocation:
        ip = computed_input
    else:
        choices = dict(spec["input"], card=allocation)
        ip = replay_input(spec["m"], slot_ps=settings["slot_ps"], guide_mm=length,
                          half_fanout=bool(spec.get("mirror")), **choices)
    aperture = Fraction(str(settings["hold"]))
    collect = topology(settings["mux_taps"], aperture.denominator, aperture.numerator)
    # The archived tree groups physical row centers by residue modulo 2**level.
    # A completely dark input subtree can be omitted. Each occupied branch
    # retains the original couplers and differential delays to preserve its FIR.
    anchors = record["stages"][0].get("physical_anchor_carriers")
    if anchors is None:
        offset=spec["output"].get("anchor_offset",0)
        anchors=[fold*b+offset for b in range(sections//8)]
    levels=range(int(math.log2(aperture.denominator)), int(math.log2(settings["mux_taps"])))
    removed=[(level,min(2**level,132)-len({k % 2**level for k in anchors})) for level in levels]
    removed_nodes=sum(n for _,n in removed)
    removed_delay=sum(n/2**(level+1) for level,n in removed)*T_PS*C_MM_PS/NG
    collector_couplers=collect["couplers_per_rail"]-2*removed_nodes
    collector_trims=collect["trees_all_binary_nodes"]-removed_nodes
    op = record["output_plan"]
    n_front = 8 if settings["front"] else 0
    front_stages=2 if n_front and settings["front_first_fraction"]<1. else 1
    output_stages=settings["output_stages"]
    active = record["stages"][0].get("active_input") or {}
    n_front -= active.get("front_guides_replaced",0)
    n_gain = 8*output_stages + n_front*front_stages
    replay_gains=active.get("guides_added",0)
    echo = record["stages"][0].get("duplicated_word") or {}
    # In the main pipeline reassemble first, then a single 1:8 destination
    # demux. The demux delay is shared along the binary tree: 4+2*2+4*1.
    timing = plan(fold, settings["slot_ps"], **spec.get("schedule",{}))
    deskew = timing["onchip_destination_delay_mm"]
    gate_length = settings["gate_length"]
    destination_length = spec["output"].get("destination_mm") or gate_length
    output_shutters = 8 if settings["gate"] == "rf" else 0
    paired_delay = 2 * (output_shutters // 2) * (gate_length + .5) * 2.23 / NG
    base_ports = 2 * (sections + n_gain)
    pump_ports = base_ports + active.get("ports_added",0)
    sites = dict(
        matrix_tracks=sections * length * a["width_mm"],
        guide_access=4 * sections * a["access_each_mm2"],
        matrix_trim=sections * a["trim_mm2"],
        pump_connections=base_ports * a["landing_mm2"],
        native_amplifiers=n_gain * a["area_per_restorer_mm2"],
        input_replay_and_fanout=ip["area_mm2"],
        collector=collector_couplers * a["splitter_mm2"]
            + collector_trims * a["filter_trim_mm2"]
            + (collect["physical_delay_difference_sum_mm_per_rail"]-removed_delay) * a["passive_width_mm"],
        new_output_bank=op.get("area_mm2_dense" if allocation == "low" else "area_mm2_component", 0.),
        destination_delay=deskew * a["passive_width_mm"],
        external_destination_landings=timing["data_fiber_ports"] * a["landing_mm2"],
        destination_demux_and_shutters=(7*destination_length + output_shutters*gate_length)*a["switch_width_mm"],
        shared_shutter_deskew=paired_delay * a["passive_width_mm"],
        active_replay_with_extra_pump_landings=active.get("area_extra_mm2",{}).get(allocation,0.),
        repeated_word_distribution=echo.get("added_dense_mm2" if allocation=="low" else "added_component_mm2",0.),
    )
    if spec["output"].get("router") == "natural" and fold > 1:
        from output_optics import natural_collector_geometry
        bank = natural_collector_geometry(fold, sections//8, settings["hold"], settings["mux_taps"])
        collector_couplers,collector_trims=bank["row_collector_couplers"],bank["trim_sites"]
        sites["collector"] = (bank["row_collector_couplers"] * a["splitter_mm2"]
                              + bank["trim_sites"] * a["filter_trim_mm2"]
                              + bank["differential_delay_mm"] * a["passive_width_mm"])
    # The amplifier-site envelopes include the 901 amplifier guides. If a
    # run lengthens a guide, reserve at least its extra occupied track.
    extra_length = n_front * max(0.,settings["input_amp_length"]-.84) + 8*max(0.,settings["output_amp_length"]-4.8)
    sites["extra_amplifier_track"] = extra_length * a["width_mm"]
    area = sum(sites.values())
    data_ports=ip["additional_data_fiber_ports"]+timing["data_fiber_ports"]
    frontage = .127*(pump_ports+data_ports)
    eo_sites = (ip["electrode_sites"] + 7 + output_shutters
                + op.get("switch_sites",0) + op.get("phase_sections",0))
    return dict(allocation=allocation, area_mm2=area, sites_mm2=sites,
        matrix_guides=sections, amplifier_guides=n_gain+replay_gains, matrix_plus_amplifier_guides=sections+n_gain+replay_gains,
        electrooptic_sites=eo_sites, nonlinear_guides_plus_electrooptic_sites=sections+n_gain+replay_gains+eo_sites,
        matrix_access_sites=4*sections, fixed_collector_couplers=collector_couplers,
        fixed_collector_trim_sites=collector_trims, input_signal_loops=ip["input_loop_count"],
        onchip_input_distribution_couplers=ip["native_spatial_couplers"]+ip["temporal_couplers_onchip"]+echo.get("added_two_port_couplers",0),
        output_reassembly_couplers=op.get("passive_couplers",0),
        pump_ports=pump_ports, additional_data_fiber_ports=data_ports, native_data_waveguides=16,
        exterior_frontage_mm=frontage, four_edge_square_minimum_mm2=(frontage/4)**2,
        tops_per_mm2=record["matched_tops"]/area,
        full_units_at_50_mm2=int(50//area),full_units_at_100_mm2=int(100//area))
