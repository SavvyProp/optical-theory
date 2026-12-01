"""Fold eight logical output sites into fewer guides with fixed coprime data rings.

An eight-slot optical signal train visits L spatial guide sites. Each local idler
ring has Q = 8/L+1 slots for L<8 and Q=1 for L=8. Output group a is only
present on time residue a (mod Q). CRT in time pairs all 8 data groups with
each logical output exactly once. This script accounts for input serialization,
output deserialization, and cross-guide alignment, not just nonlinear cores.
"""

from itertools import product
from math import gcd
from footprint import V_MM_PER_PS, delay_area, write


def tree(parts,slot,bundled):
    """Differential delays in a binary space to time merger or its time reverse."""
    w=parts
    a=0
    d=slot
    while w>1:
        w//=2
        a+=delay_area(d*V_MM_PER_PS,w) if bundled else w*delay_area(d*V_MM_PER_PS,1)
        d*=2
    return a


def trial(lanes,slot,gate_length,bundled):
    n=64;p=8
    m=p//lanes
    q=m+1 if m>1 else 1
    assert gcd(p,q)==1
    seg=p//lanes
    covered=set()
    for lane in range(lanes):
        for t in range(p*q):
            a=t%q; source=t%p
            if a<m:
                output=lane*m+a
                assert (output,source) not in covered
                covered.add((output,source))
    assert len(covered)==64
    gate=gate_length*.25
    # Since the signal train enters and exits at only one spatial station,
    # only that segment needs the (4 mm reference) signal exchange. In and
    # out adapters are per guide. Each idler rail has one local exchange.
    ls=seg*slot*V_MM_PER_PS-5-1.8-3
    li=q*slot*V_MM_PER_PS-5-1.8-3-gate_length
    if min(ls-gate_length,li)<0:return None
    mobile=delay_area(ls-gate_length,1)
    if lanes>1:
        mobile+=delay_area(ls,lanes-1) if bundled else (lanes-1)*delay_area(ls,1)
    idlers=delay_area(li,lanes) if bundled else lanes*delay_area(li,1)
    # Spatially distributed stations complete different vectors at t+g*seg;
    # delay each extracted idler train before its local temporal de-serializer.
    align=sum(delay_area(i*seg*slot*V_MM_PER_PS,1) for i in range(1,lanes))
    if lanes==8:
        # This competing all-time-train architecture *also* pays serializers.
        # The direct eight-lane layout needs none and is compared separately.
        assert q==1
    wrapper=.60/7+gate+delay_area(40*V_MM_PER_PS,1)
    components=dict(guides=lanes*1.25, couplers=lanes*4*.35,
                    input_cyclic_router=4.76, output_coarse_router=1.08,
                    input_output_temporal_guards=2*wrapper,
                    signal_exchange=gate, idler_exchange=lanes*gate,
                    input_serial_tree_gates=(p-1)*gate,
                    output_demux_tree_gates=(p-lanes)*gate,
                    input_serial_tree_delay=tree(p,slot,bundled),
                    output_demux_tree_delay=lanes*tree(m,slot,bundled),
                    signal_return=mobile,idler_return=idlers,crossguide_output_align=align,
                    phase_trim=(2*lanes+p-1+p-lanes)*.06,
                    output_amplifier_filter_mode=.75+.75+.35,output_shutter=gate,monitor_dump=1.5)
    area=sum(components.values())
    return dict(guides=lanes,time_slots_per_guide_frame=p*q,idler_time_slots=q,idler_occupied=m,
                signal_ring_slots=p,each_signal_segment_slots=seg,visit_slot_ps=slot,
                steady_gvec_s=1000/(p*q*slot),steady_tops=2*n**2/(p*q*slot),
                first_ingress_to_last_idler_exchange_ns=(p*q+(lanes-1)*seg+m-1)*slot/1000,
                gate_mm=gate_length,bundled=bundled,
                fiber_pump_interfaces=2*lanes,area_before_interfaces_mm2=area,
                total_timed_gates=1+lanes+(p-1)+(p-lanes)+3,
                device_areas=' | '.join(f'{k}={v:.4f}' for k,v in components.items()))


if __name__=='__main__':
    rows=[r for args in product((1,2,4,8),(60,75,80,100,120,160,200,240),(1.9,4.),(False,True))
          if (r:=trial(*args)) is not None]
    write('time-fold.csv',rows)
