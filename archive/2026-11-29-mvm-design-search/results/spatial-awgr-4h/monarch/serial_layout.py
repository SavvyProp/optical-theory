"""Spatially unrolled passive inter-guide links with fold, pump-I/O and clock pricing."""
import math
from local_area import local,calendar,delay_area,V_MM_PER_PS


def balanced_issues(reservations,hold,lanes):
    """Place each occupied residue near its ideal launch and verify every slot."""
    from itertools import permutations
    period=reservations*lanes;best=None
    for order in permutations(range(1,lanes)):
        residues=(0,)+order;starts=[]
        for j,r in enumerate(residues):
            target=j*reservations;off=(r-target+lanes//2)%lanes-lanes//2;starts.append((target+off)%period)
        starts=sorted(starts);sp=[(starts[(j+1)%lanes]-t)%period or period for j,t in enumerate(starts)]
        cost=(max(abs(x-reservations) for x in sp),sum((x-reservations)**2 for x in sp))
        if best is None or cost<best[0]:best=cost,starts,sp
    _,starts,sp=best
    slots={(x+s*lanes)%period for x in starts for s in range(reservations)}
    if len(slots)!=period:raise AssertionError('Duplicate reservation')
    return [s*hold/lanes for s in sp],starts


def unrolled(c):
    m=c['m'];L=int(c['unroll']);visits=m;T=1000/c.get('pitch',25.);gap=c.get('switch_gap_ps',12.);w=c.get('coupon',{}).get('length_mm',5.);gate=c['gate_mm']*.25
    if visits%L:raise ValueError('Unroll factor must divide the loaded visit count')
    loops=visits//L;tech=c.get('gate_mm',1.9);base=local({**c,'family':'taper','clock_ps':max(200.,c['clock_ps']),'pack':1});cost=base['ledger'].copy()
    for name in ['guides','couplers_per_site_four','site_trims','pump_facet_landings']:cost[name]*=L
    # Each interlayer carries one stationary optical idler and one rotating
    # data rail. A three-dimensional/multilayer trim-free exchange is still a
    # physical hypothesis. The reserved length counts the full 2M-track span.
    pitch_mm=c.get('station_spacing_mm',.35);link_len=pitch_mm+1.4
    cost['passive_interlayer_interconnect']=(L-1)*2*m*link_len*.075
    cost['planar_crossing_allowance']=(L-1)*m*.05**2
    active=L*(w+1.8)+(L-1)*link_len+3+tech
    if loops==1:
        cost['signal_holds']=cost['idler_holds']=cost['exchange_signal_and_idler']=0.
        # On a feed-forward chip the two core exchange gates per rail disappear.
        # A final native shutter and the selected AWGR wrapper stay priced.
        requested=float(c.get('feed_issue_ps',80.));minimum=max(T+gap,(2*T+gap if c['wrapper']=='duplicate' else T+gap))
        if requested<minimum:raise ValueError('Packet separation too short for wrapper')
        intervals=[requested];flight=active/V_MM_PER_PS;uniform=True;lanes=0
    else:
        lap=c['clock_ps'];lanes=c['pack'];free=lap*V_MM_PER_PS-active
        if free<0:raise ValueError('Optical train too long for folded loop')
        cost['signal_holds']=cost['idler_holds']=delay_area(free,m)
        total,mingap,ok,uniform=calendar(loops,lap,lanes,T,2 if c['wrapper']=='duplicate' else 1,1,gap)
        if not ok:raise ValueError('Folded packet spacing collision')
        cycle=loops+1;sched=[j*cycle if uniform else j for j in range(lanes)];period=cycle*lanes
        sched=sorted(s%period for s in sched);intervals=[((sched[(j+1)%lanes]-t)%period or period)*lap/lanes for j,t in enumerate(sched)]
        if c.get('balanced_launch'):intervals,_=balanced_issues(loops+1,lap,lanes)
        flight=loops*lap
    avg=sum(intervals)/len(intervals);area=sum(cost.values());n=m*c['k'];tops=2*n*n/avg
    gates=(m if loops==1 else 3*m)+(2*(m-1) if c['wrapper']=='circular' else 0)
    if c['wrapper']=='duplicate':gates+=2*m
    e05=gates*T*.25/50*1000/(n*n)
    fiber_ps=c.get('fiber_roundtrip_ps',0.);min_gap=min(intervals)
    # A fixed-length external ring must be resonant with the repeating call
    # calendar. A common return after an integer number of calendar epochs
    # always exists; count all independently filled interleaved mask packets.
    epoch=sum(intervals);copies=max(1,len(intervals)*math.ceil(fiber_ps/epoch)) if fiber_ps>0 else 1
    return dict(N=n,physical_guides=m*L,unroll=L,passes=loops,physical_awgr_radices=[m],pump_facets=2*m*L,
        tracked_guide_visits=m*visits,active_core_boundary_gates=0 if loops==1 else 2*m,active_wrap_gates=2*(m-1) if c['wrapper']=='circular' else 0,
        output_shutters=m,area_mm2=area,ledger=cost,area_complete=False,issue_ps=avg,issue_pattern_ps=intervals,flight_ps=flight,pack=lanes,
        rate_Gvecs=1000/avg,useful_TOPS=tops,TOPS_mm2=tops/area,installed_TOPS_50=math.floor(50/area)*tops,installed_TOPS_100=math.floor(100/area)*tops,
        power_mW_per_fJ=(n*n)/avg,static_extra_fJ_per_10mW=10*avg/n**2,drive_halfvolt_fJ=e05,drive_onevolt_fJ=4*e05,
        fiber_roundtrip_ps=fiber_ps,fiber_mask_copies=copies,fiber_frame_ps=(copies/len(intervals))*epoch,uniform_issue=uniform)
