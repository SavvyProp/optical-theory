"""Footprint and collision-checked frame schedule for folded dense multi-bus MVMs.

A native vector is H spatially independent buses x F simultaneous wavelengths
with F=m²d. The implemented matrix has all (H F)² independent weights. Each
signal lap is T/(H F) longer than the stationary idler lap. Every guide is
visited H m d times in one evaluation, then both registers are cleared.
"""
from functools import lru_cache
from itertools import product
from math import floor,gcd
from pathlib import Path
import csv,gzip,json
import numpy as np
from geometry_budget import delay_area,V_MM_PER_PS,router_site
from interleaved_budget import bundle_area
HERE=Path(__file__).resolve().parent


@lru_cache(maxsize=4096)
def input_macro(m,g,pitch,tech):
    if m%g or m>8:return None
    T=1000/pitch
    # One independent passive frequency selector and its split-and-delay
    # outputs. None of these internal routing cells is electrically clocked.
    mux=router_site(g,pitch,tech,False)['area'] if g>1 else 0.
    split=(m-g)*(.60/7)
    delays=sum(bundle_area(l*T/m*V_MM_PER_PS,g) for l in range(1,m//g))
    trims=(m-g)*.06
    return dict(fine_selector=mux,splitters=split,branch_delays=delays,branch_trims=trims,
                area=mux+split+delays+trims)


@lru_cache(maxsize=16384)
def schedule(h,m,d,pitch,clock,streams,clear=1,swgap=8.,kind='uniform-walk',native_F=0,visits=0,final_return=False):
    n=native_F or h*m*m*d;V=visits or h*m*d;C=V+clear;period=C*clock;slot=clock/streams
    T=1000/pitch;step=T/n if kind=='uniform-walk' else 0.;guard=(V-1)*step if kind=='uniform-walk' else (m-1)*T/(m*m)
    regular=gcd(C,streams)==1
    starts=[j*(C if regular else 1)*slot for j in range(streams)]
    def mingap(times):
        groups=sorted((x%period,width) for x,width in times)
        return min((groups[(i+1)%len(groups)][0]+(period if i+1==len(groups) else 0.))-x-w for i,(x,w) in enumerate(groups))
    signal=[];idler=[]
    for start in starts:
        for k in range(C):
            # Dark clear accounts for the previous register's last residual
            # arrival. It reserves that optical mode until the clear completes.
            off=min(k,V if final_return else V-1)*step
            signal.append((start+k*clock-guard+off,T+guard));idler.append((start+k*clock,T))
    mg_s=mingap(signal);mg_i=mingap(idler);mg_input=mingap([(j,2*T) for j in starts]);mg_out=mingap([(j,T) for j in starts]);
    use=min(mg_s,mg_i,mg_input,mg_out)>=swgap-1e-8
    issue=period/streams
    return dict(schedule_ok=bool(use),uniform_starts=regular,issue_ps=issue,first_to_last_guide_ps=(V-1)*clock,
        core_slot_ps=slot,signal_window_ps=T+guard,idler_window_ps=T,signal_idler_walk_per_hop_ps=step,
        max_accumulated_relative_walk_ps=guard,input_copy_source_window_ps=2*T,minimum_signal_guard_ps=mg_s,
        minimum_idler_guard_ps=mg_i,minimum_ingress_guard_ps=mg_input,minimum_egress_guard_ps=mg_out,
        required_transition_and_jitter_guard_ps=swgap,full_supercycle_ps=period,streams=streams,
        vector_rate_Gs=(1000/issue if use else 0.),useful_TOPS=(2*n*n/issue if use else 0.))


def audit(h,m,d,g,pitch,clock,gate,streams,tech='experimental-proxy',bundled=True,fit_guard=0,
          routing_allowance=0.,kind='uniform-walk'):
    F=m*m*d;n=h*F;B=h*m;V=B*d;T=1000/pitch
    t=schedule(h,m,d,pitch,clock,streams,kind=kind);macro=input_macro(m,g,pitch,tech)
    if not macro:return None
    idfree=clock*V_MM_PER_PS-(5+gate+1.8+3.)
    sigfree=idfree+t['signal_idler_walk_per_hop_ps']*V_MM_PER_PS
    if min(idfree,sigfree)<0:return None
    reg=lambda L:bundle_area(L,B) if bundled else B*delay_area(L,1)
    optgate=gate*.25
    sites=dict(nonlinear_guides=B*1.25,pump_and_mode_couplers=B*4*.35,
        local_signal_exchange=B*optgate,local_idler_exchange=B*optgate,local_register_trims=2*B*.06,
        signal_time_registers=reg(sigfree),idler_time_registers=reg(idfree),
        native_input_guard_split=h*.60/7,native_input_timed_merger=h*optgate,
        native_input_copy_delays=bundle_area(T*V_MM_PER_PS,h),native_input_selector_and_branches=h*macro['area'],
        broadband_native_star=h*(m-1)*(.60/7),native_release_apertures=h*optgate,native_gain_filter_mode=h*(.75+.75+.35),
        control_and_monitor=h*1.5,external_fiber_landings=2*B*.0381,
        native_bus_access=2*.5*(.1+.015*h),dedicated_star_fanout=2*h*(.1+.015*m)*1.5,
        residual_routing_allowance=routing_allowance)
    area=sum(sites.values());tops=t['useful_TOPS'];span=2*F-1+2*fit_guard
    # The pulse/E calculation is electrical at each driven electrode. Separate
    # references may share a clock but retain every physical capacitive load.
    gates=2*B+2*h;pulses=4*B+2*h
    # The signal exchange covers the longer signal interval, the idler exchange
    # only the idler pulse; both load/clear. The two-copy timed input merger
    # changes state once at its splice and once during the blank return.
    sum_ps=(2*B*(T+t['max_accumulated_relative_walk_ps'])+2*B*T+2*h*T)
    return dict(h=h,m=m,d=d,g=g,n=n,comb_teeth_per_native_rail=F,coincident_independent_spatial_modes=h,
        grid_teeth=span,pump_span_THz=(span-1)*pitch/1000.,source_within_archive=span<=516 and (span-1)*pitch<=6500,
        pitch_GHz=pitch,clock_ps=clock,gate_length_mm=gate,tech=tech,bundled=bundled,schedule=kind,**t,
        area_mm2=area,intrinsic_TOPS_per_mm2=tops/area,installed_TOPS_50=floor(50/area)*tops,
        installed_TOPS_100=floor(100/area)*tops,pic_guides=B,active_visits_per_guide=V,total_guide_transits=V*B,
        additional_dark_clear_visits=B,useful_MAC_per_active_transit=F,maximum_physical_AWGR_radix=(g if g>1 else 0),
        AWGR_or_spectral_selector_sites=h if g>1 else 0,output_broadband_stars=h,
        additional_input_passive_splitters=h*(m-g),fiber_pump_interfaces=2*B,native_buses=h,amplifiers=h,
        fast_control_loads=gates,complete_control_windows_per_vector=pulses,edges_per_vector=2*pulses,
        sum_gate_on_ps_per_vector=sum_ps,added_fj_per_MAC_0p1_pJ_pulse=100*pulses/n**2,
        added_fj_per_MAC_1V_50ohm=1000*sum_ps/(50*n**2),added_fj_per_MAC_per_static_mW=t['issue_ps']/n**2,
        differential_signal_length_per_hop_um=t['signal_idler_walk_per_hop_ps']*V_MM_PER_PS*1000,
        sites=sites,input_macro=macro)


def main():
    frontier={};sample=[];n=0
    with gzip.open(HERE/'bank-geometry.csv.gz','wt',newline='',compresslevel=3) as f:
        writer=None
        for h,m,d in product((1,2,3,4,6,8),range(1,9),range(1,33)):
            F=m*m*d
            if 2*F-1>516:continue
            for g in [g for g in [1,2,3,4,5,6,7,8] if m%g==0]:
                for pitch,clock,gate,streams,tech in product((12.5,25.,50.),(120.,160.,200.,240.),(1.9,4.),(1,2,3,4),('drawn-arm-floor','experimental-proxy')):
                    if (2*F-2)*pitch>6500:continue
                    row=audit(h,m,d,g,pitch,clock,gate,streams,tech)
                    if not row or not row['schedule_ok']:continue
                    if h in (1,2,4) and m in (4,8) and d in (1,2,4) and pitch==25. and clock in (160.,200.) and gate==1.9 and streams==2 and g in (2,m) and tech=='experimental-proxy':sample.append(row)
                    row={k:v for k,v in row.items() if k not in ('sites','input_macro')};n+=1
                    if writer is None:writer=csv.DictWriter(f,row.keys());writer.writeheader()
                    writer.writerow(row)
                    for B in (50,100):
                        if row['area_mm2']>B:continue
                        for cls,present in [('all',True),('physical-spatial',h>1),('one-bus',h==1)]:
                            if not present:continue
                            for objective,score in [('width',(row['n'],row['intrinsic_TOPS_per_mm2'])),('density',(row['intrinsic_TOPS_per_mm2'],)),('installed',(row[f'installed_TOPS_{B}'],row['n']))]:
                                key=f'{B} {tech} {cls} {objective}'
                                if key not in frontier or score>frontier[key][0]:frontier[key]=(score,row)
    (HERE/'bank-geometry-frontiers.json').write_text(json.dumps({k:v[1] for k,v in frontier.items()},indent=1)+'\n')
    (HERE/'bank-selected-ledgers.json').write_text(json.dumps(sample,indent=1)+'\n')
    print(n,'finite, width- and clock-legal footprint configurations')

if __name__=='__main__':main()
