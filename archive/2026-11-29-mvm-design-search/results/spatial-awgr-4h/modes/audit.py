"""Physical occupancy, optical flight, paths and matched gate budgets for ring candidates."""
import json,math,sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
from weak import HERE,ROOT,layout
from electrical import budget
sys.path.insert(0,str(ROOT/'results/monarch-8x8-1h/fabric'))
from footprint import delay_area,V_MM_PER_PS

def optical_calendar(c):
    a=layout(c);m,k,p=c['modes'],c['teeth'],c['parallel'];inner=k//p;V=m*inner
    slot=c['slot_ps'];B=c.get('pack_vectors',1);C=a['slots'];T=1000/c.get('spacing_ghz',25.)
    cycle=C*slot;uniform=c.get('pack_pattern')=='uniform'
    origins=(np.arange(B)*C*slot/B if uniform else np.arange(B)*slot/B)
    tt=np.arange(V);q=tt%inner
    rotor=c.get('temporal_rotor',False)
    if rotor:shifts=[tt*0.]
    elif c.get('route')=='travel':shifts=[tt/(m*k)*T]
    elif c.get('route')=='serpentine':shifts=[q*p/k*T,(inner-1-q)*p/k*T]
    else:shifts=[q*p/k*T]
    mingap=float('inf');clear_gap=float('inf');min_reference=float('inf')
    for sh in shifts:
        arrivals=np.sort(((origins[:,None]+tt[None,:]*slot+sh[None,:])%cycle).ravel())
        gap=np.diff(np.r_[arrivals,arrivals[0]+cycle])
        mingap=min(mingap,float(np.min(gap)))
        # With independent S/I gates the signal returns one more time to
        # its normal circulation/load gate so the old register can be cleared.
        # A paired return dumps both on its final active visit instead.
        if c.get('paired_return',False):
            clear_gap=min(clear_gap,float(np.min(gap)))
        else:
            dx=(sh[-1]-sh[-2]) if len(sh)>1 and inner>1 else 0.
            clear=((origins+V*slot+sh[-1]+dx)%cycle).ravel()
            together=np.sort(np.r_[arrivals,clear])
            clear_gap=min(clear_gap,float(np.min(np.diff(np.r_[together,together[0]+cycle]))))
    mid=np.sort(((origins[:,None]+tt[None,:]*slot)%cycle).ravel())
    min_reference=float(np.min(np.diff(np.r_[mid,mid[0]+cycle])))
    ed=c.get('read_gate_ps',0.);margin=c.get('read_margin_ps',0.)
    guard=max(12.,2*ed)
    safe_signal=(T if rotor else 2*T)+2*margin+guard
    safe_idler=T+2*margin+guard
    run=origins[:,None]+tt[None,:]*slot
    recurrence=True
    if uniform:
        recurrence=len(set(np.round(np.mod(tt*slot,C*slot/B),5)))==V
    return dict(min_signal_start_separation_ps=mingap,min_signal_with_postcompute_clear_ps=clear_gap,
        min_pump_or_idler_separation_ps=min_reference,
        signal_support_plus_clearance_ps=safe_signal,idler_support_plus_clearance_ps=safe_idler,
        signal_margin_ps=min(mingap,clear_gap)-safe_signal,pass_signal_packet=min(mingap,clear_gap)+1e-7>=safe_signal,
        pass_idler_packet=min_reference+1e-7>=safe_idler,one_copy_uniform_pump_period_ok=recurrence if uniform else None,
        uniform_rate=uniform or B==1,
        branch_detail='All orientations and source groups. Fixed offsets of the P branches cancel in same-guide gap differences.')

def floorplan(c,bundled=True):
    a=layout(c);m,k,p=c['modes'],c['teeth'],c['parallel'];slot=c['slot_ps']
    route=c.get('route','block');T=1000/c.get('spacing_ghz',25.);vel=V_MM_PER_PS
    dualtree=c.get('dual_mode_tree',False)
    rotor=c.get('temporal_rotor',False)
    bs=c.get('common_bus') in ('signal','both') and p>1
    bi=c.get('common_bus') in ('idler','both') and p>1
    st=1 if bs else p;it=1 if bi else p;g=c.get('gate_mm',4.)
    levels=math.ceil(math.log2(p));tr=2*.18*levels
    # Unit cells lie around a cyclic perimeter, with neighboring P-guide
    # modules connected by a short unidirectional ribbon. Two links use
    # opposite sides when M=2. Empty inside area may host sibling processors.
    link=.65+.25*p;local_access=2.0;mix=1.8;guide=c.get('ppln_mm',5.)
    multi=route!='travel' and m>1
    sgates=(3 if multi else 1)*g
    dg=p/k*T if route!='travel' else T/(m*k)
    d_branch=(p-1)/(p if route=='travel' else k)*T*vel
    sig_fixed=guide+mix+sgates+local_access+(tr+(0. if dualtree else d_branch) if bs else 0.)
    if rotor:sig_fixed+=2*g
    idle_fixed=guide+mix+g+local_access+(tr if bi else 0.)
    if c.get('mid_gain_db',0.):idle_fixed+=2*g+4.
    sf=[];diff=[];ifs=[]
    for j in range(m):
        local=(slot+(-dg if route=='serpentine' and j%2 else dg))*vel
        if rotor:
            step=c.get('rotor_step',0) or (k//2-1 if k>=4 else 1)
            short=(slot-(1-step/k)*T)*vel-sig_fixed
            sf.append(short-(link if m>1 else 0.));diff.append(link if m>1 else 0.)
        elif route=='travel':
            free=local-sig_fixed-(link if m>1 else 0.)
            sf.append(free);diff.append(0.)
        elif m==1:sf.append(local-sig_fixed);diff.append(0.)
        else:
            # Bypass the local fractional-delay return before starting the
            # next block. Serpentine alternates fixed site signs, so each
            # traveling source starts its neighbor with exactly the same shift.
            exchange=(slot-(0 if route=='serpentine' else (1-p/k)*T))*vel
            local_free=local-sig_fixed
            exchange_free=exchange-sig_fixed-link
            sf.append(min(local_free,exchange_free));diff.append(abs(local_free-exchange_free))
        ifs.append(slot*vel-idle_fixed)
    def da(L,traces):
        if L<=1e-10:return 0.
        return delay_area(float(L),traces) if bundled else traces*delay_area(float(L),1)
    led=dict(device_sites=a['site_mm2'],pump_fiber_landings=a['facets_mm2'],
             separate_dichroic_and_low_mode_routers=2*m*p*.35,
             native_output_mode_transition=m*.35,
             one_period_input_guard=m*da(T*vel,1),
             signal_common_flight=sum(da(max(0,x),st) for x in sf),
             signal_alternate_route_delay=sum(da(x,st) for x in diff),
             idler_flight=sum(da(max(0,x),it) for x in ifs),
             neighbor_access=(m*link*(.10+.015*(st-1)) if m>1 else 0.),
             local_access=m*local_access*((.10+.015*(st-1))+(.10+.015*(it-1))),
             native_chip_access=2*m*.5*.11,monitor_dump_and_alignment=1.5,
             pump_edge_fanout=.75*(.1+.127*(2*m*p-1)))
    # Actual fixed static branch delays appear in addition to the shared
    # bank's single local flight. Charging all P arms is conservative.
    if bs:led['signal_arm_alignment']=m*sum(da(d_branch,1) for _ in range(p))
    elif p>1:led['private_branch_initial_delay']=m*sum(da(j*d_branch/(p-1),1) for j in range(1,p))
    if route=='serpentine':led['alternate_native_input_offsets']=m//2*da((1-p/k)*T*vel,1)
    if rotor:
        led['one_period_input_guard']=0.
        led.pop('private_branch_initial_delay',None)
        led['repeated_rotor_long_arm']=m*da(T*vel,p)
        led['initial_arm_rotors']=m*max(0,p-1)*da(T*vel,1)
    if c.get('soa_group',1)>1:
        group=c['soa_group'];d=c.get('tdm_gap_ps',80.)*vel
        led['serial_amp_in_and_out_delays']=2*(m//group)*sum(da(j*d,1) for j in range(1,group))
    for key in ('signal_tap','idler_tap'):
        if c.get(key,1.)<1:led[key+'_matched_bypass']=m*da(guide,p)
    paired=c.get('paired_return',False)
    if paired:
        # Between exchanges both lower fields occupy distinct modes on the
        # same path. The native mode sorter/merger is on the exchanged arm.
        led['idler_flight']=0.
        led['local_access']=m*local_access*(.10+.015*(st-1))
        led['dual_exchange_idler_wire']=m*link*(.10+.015*(st-1))
        led['dual_exchange_differential_correction']=m*da(abs(dg)*vel,p)
        if dualtree:
            L=c.get('dual_delay_mm',0.)
            led.pop('signal_arm_alignment',None)
            led['distributed_equal_birefringent_arm_copies']=m*max(0.,da(L,p)-da(L,1))
            led['odd_site_common_delay_offset']=m/2*da(d_branch,1)
    dual_available=min(sf+ifs) if dualtree else slot*vel-sig_fixed
    return dict(positive_flight=min(sf+ifs)>=-1e-9 and (not dualtree or dual_available>=c.get('dual_delay_mm',0.)-1e-9),
                shortest_signal_free_mm=min(sf),shortest_idler_free_mm=min(ifs),
                available_dual_delay_length_mm=dual_available if paired else None,
                required_abs_group_index_difference=(.299792458*abs(dg)/max(1e-10,dual_available) if paired else None),
                nominal_occupied_optical_mm2=sum(led.values()),area_ledger=led,co_wind_equal_rails_per_module=bundled,
                assumptions=dict(PPLN_length_mm=guide,EO_path_per_gate_mm=g,triplexer_pair_path_mm=mix,shared_tree_layer_mm=.18,
                                 local_access_mm=local_access,each_neighbor_link_mm=link,SOA_sites_included=True,
                                 pump_fiber_and_electrical_driver_area_excluded=True,mask_routing_complete=False))
def evidence(r):
    c=r['config'];timing=optical_calendar(c);placed=floorplan(c);unbundled=floorplan(c,False)
    a=layout(c);nom=placed['nominal_occupied_optical_mm2'];n=c['modes']*c['teeth']
    return dict(name=r.get('name'),capabilities=dict(n=n,arbitrary_coefficients=n*n,useful_MACs_per_guide_transit=c['teeth'],
                distinct_pump_teeth=2*c['teeth']-1,pump_span_THz=(2*c['teeth']-2)*c.get('spacing_ghz',25.)/1000),
                clock=timing,priced_site_and_strip_mm2=a['counted_area_mm2'],provisional_cell_plan=placed,
                individual_coils_mm2=unbundled['nominal_occupied_optical_mm2'],
                conditional_density=r['tops']/nom,technical_budget=budget(r))
if __name__=='__main__':
    for src in ('fixed-96','bus-independent-96'):
        ff=HERE/(src+'.jsonl')
        if not ff.exists():continue
        x=[evidence(r) for r in map(json.loads,ff.open()) if 'stages' in r]
        (HERE/(src+'-audit.json')).write_text(json.dumps(x,indent=1)+'\n')
        for z in x: print(z['name'],z['clock']['signal_margin_ps'],z['provisional_cell_plan']['shortest_signal_free_mm'],z['provisional_cell_plan']['nominal_occupied_optical_mm2'])
