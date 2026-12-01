"""Optimistic dedicated-site and finite-flight budgets of the rotating-input tile bank.

The external fiber with all pump-return controls is off the PIC. Its sixteen PIC
interfaces and any remaining exclusive routing are left explicit, as in the
four-guide reference. This is a bill of candidate sites, not a routed die.
"""

import csv
from functools import lru_cache
from itertools import product
from math import gcd
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.append(str(ROOT/'results/native-dfg-layout/geometry'))
from delays import double_spiral


V_MM_PER_PS = .299792458 / 2.2
B = 8
N = B**2


@lru_cache(maxsize=None)
def delay_area(length_mm, tracks):
    if length_mm < 0:
        raise ValueError('negative free-flight allowance')
    if length_mm < 3.5:
        # Optimistic short straight corridor incl. 50 um per side, 15 um pitch.
        return length_mm * (.100 + .015 * max(0, tracks-1))
    info, _ = double_spiral(length_mm, tracks, pitch=.015, radius=.25, turn_radius=.25,
                           samples_per_turn=320)
    return float(info['area_mm2'])


def footprint(lap_ps, layout, shared_parallel_corridor, gapped, delay_compression,
              compact_gate=False):
    """Each local accumulator feeds the guide idler mode coherently in the next lap.

    In the shared-bus version, an 8-port coarse mux supplies the native bus
    (circulate/extract dark next state), and a second coarse demux fans it back to
    all stationary guide ports. In the local version each lane has a fixed group
    filter in its idler return and only crosses the coarse combiner at output.
    """
    assert layout in ('local_idler', 'shared_idler')
    # Archive PPLN guide, input/output pump and mode couplers, and gate rectangle.
    gate_l = 1.9 if compact_gate else 4.
    gate_area = gate_l * .25
    os_per_mm = gate_area
    path = lap_ps * V_MM_PER_PS
    # Dedicated gates count below includes one exchange on each rail. Except for
    # two fixed mode + dichroic pairs, main-guide/gate flight is part of the lap.
    # Access routes are unknown; 3/8 mm are explicit equivalent lengths.
    sig_free = path - (5 + gate_l + 1.8 + 3)
    idl_fixed = 5 + gate_l + 1.8 + (3+1 if layout == 'local_idler' else 8+2.2)
    idl_free = path - idl_fixed
    if min(sig_free, idl_free) < 0:
        return None
    signals = 1 if shared_parallel_corridor else B
    signal_tracks = B if shared_parallel_corridor else 1
    idlers = 1 if (shared_parallel_corridor or layout == 'shared_idler') else B
    idler_tracks = B if (shared_parallel_corridor and layout == 'local_idler') else 1
    # The compressed-area sensitivity credits winding adjacent equal-length
    # tracks together. It assumes the additional fan-in/out fits in their
    # permitted flight and is not a claim that eight separated guides abut.
    signal_delay = signals * delay_area(sig_free, signal_tracks)
    idler_delay = idlers * delay_area(idl_free, idler_tracks)
    components = dict(
        guides=B*1.25,
        pump_and_signal_mode_routers=B*4*.35,
        input_exchange=B*os_per_mm,
        idler_exchange=(B if layout == 'local_idler' else 1)*os_per_mm,
        phase_trims=2*B*.06,
        passive_input_replicator_and_timed_merger=.60/7+os_per_mm,
        common_input_guard_delay=delay_area(40*V_MM_PER_PS, 1),
        input_fine_demux=4.76,
        output_coarse_devices=1.08*(1 if layout == 'local_idler' else 2),
        local_idler_group_filters=.75*(B if layout == 'local_idler' else 0),
        input_registers=signal_delay,
        idler_registers=idler_delay,
        output_shutter=os_per_mm,
        output_amplifier_filter_mode=.75+.75+.35,
        monitoring_dump=1.5,
    )
    if not delay_compression:
        # Common native output may need a second temporal guard/crop assembly
        # to recover rectangular full-packet modes through a spectral mux.
        # A trial duplicator only at input cannot establish this by itself.
        components['second_guard_allowance'] = .60/7 + os_per_mm + delay_area(40*V_MM_PER_PS,1)
    area = sum(components.values())
    return dict(layout=layout, native_bin_group_pitch=16 if gapped else 8,
                physical_guides=B, pump_fiber_ports=2*B, pic_area_mm2=area,
                extra_interface_and_exclusive_routing_mm2='unpriced',
                component_area_budget='; '.join(f'{k}={v:.4f}' for k,v in components.items()),
                input_exchange_count=B, idler_exchange_count=B if layout=='local_idler' else 1,
                common_timed_switch_count=2 + (not delay_compression),
                signal_return_rails=B, idler_return_rails=B if layout=='local_idler' else 1,
                signal_free_length_each_mm=sig_free, idler_free_length_each_mm=idl_free,
                path_length_per_lap_mm=path, delay_site_mm2=signal_delay+idler_delay,
                common_parallel_spiral_assumed=shared_parallel_corridor,
                one_input_guard_only=delay_compression, gate_length_mm=gate_l,
                lap_ps=lap_ps, headroom_under_50=50-area, headroom_under_100=100-area)


def schedule(lap, streams, clear, switch_ps, packet=40):
    slot = lap/streams
    cycle = B+clear
    # Integer-slot schedule: inject one packet every (B+clear) slots, it
    # revisits the guides after exactly streams slots. Coprime gives a unique
    # phase and permits strictly regular starts at the offered utilization.
    regular = gcd(streams, cycle) == 1
    fast_enough = slot >= packet+switch_ps
    # Confirm no conflicting visits in one complete repeating schedule.
    if regular:
        table = [(j*cycle + k*streams) % (streams*cycle)
                 for j in range(streams) for k in range(cycle)]
        assert len(set(table)) == len(table)
    period = cycle*slot
    return dict(lap_ps=lap, packet_ps=packet, switch_gap_ps=switch_ps, streams=streams,
                visit_slot_ps=slot, clearing_laps=clear, regular_uniform_issue=regular,
                enough_slot_for_packet_and_switch=fast_enough, conditional_gvec_s=1000/period,
                conditional_tops=2*N**2/period, first_to_last_guide_start_ns=(B-1)*lap/1000)


def write(name, rows):
    with (HERE/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader(); writer.writerows(rows)


if __name__ == '__main__':
    laps = [100, 120, 150, 160, 180, 200, 240, 300, 1000/3, 400, 480, 600]
    area = [r for args in product(laps, ('local_idler','shared_idler'),
                                   (False,True),(False,True),(False,True),(False,True))
            if (r:=footprint(*args)) is not None]
    write('footprint.csv', area)
    write('schedule.csv', [schedule(*args) for args in product(laps, (1,2,3,4,5,6,8), (0,1,2), (10,35,80,160))])
