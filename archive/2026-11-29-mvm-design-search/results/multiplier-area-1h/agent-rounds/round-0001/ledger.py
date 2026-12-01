"""Optical layout reservations for fixed eight temporal branches."""
from math import pi,gcd
import numpy as np

LIGHT=.299792458/2.2  # mm/ps
def calendar(n):
    k=8;h=n//k
    assert n%k==0
    stride=h+1
    while gcd(stride,5)!=1:
        stride+=1
    frame=k*stride
    events=[(stride*b+5*m)%frame for b in range(k) for m in range(h)]
    assert len(set(events))==n
    clear=[(stride*b+5*h)%frame for b in range(k)]
    assert not set(events)&set(clear)
    return dict(width=n,slot_ps=64,launch_stride_ps=stride*64,sfg_lap_ps=320,
                frame_ps=frame*64,rate_Hz=1e12/(frame*64),events_checked=len(events),
                min_SFG_event_spacing_ps=64*min(np.diff(sorted(events)+[min(events)+frame])),
                guarded_packet_ps=40*(1+(h-1)/n),gate_settle_ps=12,
                last_branch_final_visit_ps=(7*stride+5*(h-1))*64,
                guaranteed_empty_return_slots=len(set(clear)))

def ledger(n=64,pitch=.015,clearance=.30,parts_scale=1.,five=False):
    timing=calendar(n);circ=timing['launch_stride_ps']*LIGHT
    # 4 mm gate electrode within each serial loop, 5+2x4 mm in compute loop.
    # Include both branches of each DDL; matched bypass/access in routing.
    schedules={'native_SFG_return':320*LIGHT-13,
               'raw_idler_SFG_return':(320-40/n)*LIGHT-13,
               'native_serial_distributor':circ-4,'idler_serial_accumulator':circ-4,
               'input_guard_duplicate':40*LIGHT}
    if five:
        for band in ('raw','native','read_pump'):
            schedules['DFG_return_'+band]=320*LIGHT-13
    costs={key:4*(.25**2+pitch*length/pi) for key,length in schedules.items()}
    # Adaptive circular register: fixed 40 ps differential and common offset,
    # three binary delay pairs. Each tile has its own minimum bend enclosure.
    base_offset=40*(n//8-1)/n
    for name,delay in [('wrap',40),('base_offset',base_offset),('bit0',5),('bit1',10),('bit2',20)]:
        schedules[name]=delay*LIGHT
        costs[name]=4*(.25**2+pitch*schedules[name]/pi)
    sites={'SFG_and_DFG_guides':(2,1.25),
           'SFG_add_drop_gates':(4,1.),'variable_serial_split_and_collect_MZIs':(2,1.),
           'input_guard_tap_and_join_MZIs':(2,1.),'pre_register_crop_and_output_accept_gates':(2,1.),
           'register_wrap_MZIs':(2,1.),'three_bit_delay_selectors_MZIs':(6,1.),
           'global_phase_trims_serial_loops_SFG_and_register':(5,.06),
           'triplexers_each_two_coarse_dichroic_couplers':(4,.35),
           'bare_native_gain_die':(1,.75),'monitor_dump_and_short_access_aggregate':(1,1.5)}
    if five:
        sites['DFG_gates']=(6,1.)
    site_area=sum(count*each for count,each in sites.values())*parts_scale
    delay_area=sum(costs.values())
    area=(site_area+delay_area)*(1+clearance)
    return dict(area_mm2=area,area_kind='assembly',physical_scope='from prepared data, weight masks and read-tone ports to restored native comb; one stage including bare gain die',
        device_sites_count_and_unit_mm2=sites,site_area_mm2=site_area,site_area_scale=parts_scale,
        passive_length_mm=schedules,delay_area_by_path_mm2=costs,delay_area_mm2=delay_area,
        routing_clearance_mm2=(delay_area+site_area)*clearance,pitch_mm=pitch,bend_radius_mm=.25,
        silicon_verified=False,assumptions='Fourier nominal 5x0.25 mm nonlinear, 4x0.25 mm MZI, 0.25 mm spiral radius, 2.2 group index. Five phase trims each 0.06 mm2; layout assumes co-routed short DDL bypasses, WDM ports and die transitions in clearance. No local masks or DFG tone storage between vectors.',
        timing=timing,GMAC_s_mm2=n*n*timing['rate_Hz']/1e9/area)
