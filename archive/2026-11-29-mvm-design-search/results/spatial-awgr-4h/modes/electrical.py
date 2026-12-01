"""Explicit per-vector physical gate pulses and separate optical-DC sensitivities."""
import json,math
from dataclasses import asdict
from pathlib import Path
from weak import HERE,layout

def gate_schedule(c):
    m,k,p=c['modes'],c['teeth'],c['parallel'];V=m*k//p;inner=k//p
    S=m if c.get('common_bus') in ('signal','both') else m*p
    I=m if c.get('common_bus') in ('idler','both') else m*p
    a=layout(c);slot=a['slot_ps'];T=1000/c.get('spacing_ghz',25.)
    edge=c.get('read_gate_ps',0.) or c.get('edge_ps',1.5);margin=c.get('read_margin_ps',0.)
    rotor=c.get('temporal_rotor',False)
    Wsig=(T if rotor else 2*T)+2*margin;Wi=T+2*margin
    signal_start=0. if rotor else -T
    start=[t for t in range(V)]
    groups=[]
    def add(name,sites,offsets,flat,transition,shared):
        if not sites or not offsets:return
        groups.append(dict(purpose=name,physical_sites_fired_per_event=sites,clock_offsets_ps=offsets,
                           flat_top_ps=flat,rise_and_fall_each_ps=transition,
                           physical_pulses_per_vector=sites*len(offsets),clock_fanout=shared))
    add('native input aperture',m,[signal_start],Wi,edge,'common across native ports')
    if c.get('guard_device','active')=='active' and not rotor:
        add('guard splice',m,[0.],T,c.get('edge_ps',1.5),'common across native ports')
    add('signal register load',S,[signal_start],Wsig,edge,'shared across modes, branch deskew can need separate clock taps')
    if c.get('paired_return',False):
        add('paired mode read and complete register dump',S,[start[-1]*slot-T],Wsig,edge,
            'one polarization-insensitive gate sends idler to egress and signal to its static dump')
        add('native idler window after common trim',m,[start[-1]*slot],Wi,edge,
            'one final shutter per native output rail')
    else:
        add('signal register clear',S,[(start[-1]+1)*slot+signal_start],Wsig,edge,'same hardware as load, second high pulse')
        add('idler register extraction and output aperture',I,[start[-1]*slot],Wi,edge,'common idler timing across all branches')
    if c.get('route','block')!='travel' and m>1:
        offsets=[j*inner*slot+signal_start for j in range(1,m)]
        add('outgoing and incoming neighbor selectors',2*S,offsets,Wsig,edge,'two source/destination clock taps per exchange, shared across native modes')
    if c.get('mid_gain_db',0.)>0:
        add('insert and return intermediate idler SOA',2*I,[(V//2-1)*slot],Wi,edge,'common across serviced idler rails')
    if rotor:
        u=c.get('rotor_step',0) or (k//2-1 if k>=4 else 1)
        ed=c.get('rotor_edge_ps',1.5)
        for br in range(1,p):
            add(f'initial split and merge of rotor arm {br}',2*m,[-T+br*T/p],br*T/p,ed,
                'one timing pair for that arm index across the sites')
        add('circulating signal interval split and merge',2*m*p,[(q+1)*slot for q in range(V-1)],T*u/k,ed,
            'both EO gates switch once per visit on every private rail')
    g=c.get('soa_group',1)
    if g>1:
        banks=m//g;J=int(math.log2(g));gap=c.get('tdm_gap_ps',80.)
        for j in range(g):
            active=j.bit_count()
            if active:
                add(f'binary egress mux/demux at lane {j}',2*banks*active,[start[-1]*slot+j*gap],
                    Wi,edge,'physically distinct binary-tree taps, synchronized across SOA banks')
    pulses=sum(z['physical_pulses_per_vector'] for z in groups)
    tops=sum(z['physical_pulses_per_vector']*z['flat_top_ps'] for z in groups)
    equiv=sum(z['physical_pulses_per_vector']*(z['flat_top_ps']+2*z['rise_and_fall_each_ps']/3) for z in groups)
    def guide_skews(t):
        # These offsets are measured at each nonlinear guide. A pad's clock
        # also subtracts its fixed electrical and optical flight to that
        # reference plane. Shared signal registers use the arm-0 origin.
        travel=c.get('route')=='travel'
        def shift(site,arm):
            if rotor:return 0.
            if travel:return T*(t/(m*k)+arm/p)
            q=t%inner
            if c.get('route')=='serpentine' and site%2:q=inner-1-q
            return T*(q*p+arm)/k
        return [[round(shift(site,arm),6) for arm in range(1 if S==m else p)] for site in range(m)]
    deskew=dict(first_load_signal_skews_ps=guide_skews(0),last_encounter_signal_skews_ps=guide_skews(V-1),
                exchange_arrival_skews_ps=[dict(after_visit=j*inner,skews_ps=guide_skews(j*inner))
                                            for j in range(1,m)] if c.get('route')!='travel' else [],
                aperture_reference='Group clock offsets reference the aligned idler. Add the fixed site/arm signal skew where applicable. Address a common signal register before branch fanout.')
    return dict(device_pulses=pulses,voltage_edges=2*pulses,flat_top_device_ps=tops,
        equivalent_device_ps_linear_ramps=equiv,
        nominal_mask_packets_supplied_or_returned=m*p*V,requires_per_tooth_electrical_controls_on_chip=False,
        groups=groups,deskew=deskew,scope='Normally passive return paths; each driven cross/clear action and each addressed termination is charged. Off-chip pump launch, correction and memory switching are external.')
def budget(record):
    c=record['config'];s=record['stages'];n=c['modes']*c['teeth']
    a=layout(c);sch=gate_schedule(c);rate=a['rate_gvec_s'];cost=max(z['pj_vector'] for z in s)
    amps=a['components']['gain_die'];out=[]
    for Vdc in (0.,.5,1.,2.2):
        drv=sch['equivalent_device_ps_linear_ramps']*Vdc**2/50.
        rem=(.01*n*n-cost-drv)*rate
        out.append(dict(pulse_V=Vdc,gate_pj_per_vector=drv,core_plus_gates_fj=(cost+drv)*1000/(n*n),
                        remaining_for_all_DC_mW_at_10fJ=rem,remaining_each_bare_SOA_mW_if_equal=rem/amps))
    caps=[]
    for load_fF in (25.,100.,250.):
        # Ordinary resistively driven capacitor with no energy recovery.
        switch_pj=sch['device_pulses']*load_fF*.001
        caps.append(dict(load_fF=load_fF,V=1.,gate_pj_per_vector=switch_pj,
                         core_plus_gate_fj=(cost+switch_pj)*1000/n**2))
    return dict(name=record.get('name'),width=n,rate=rate,SOA_sites=amps,core_fj=cost*1000/n**2,
                driver_schedule=sch,terminated_50_ohm=out,capacitive_sensitivity=caps)
if __name__=='__main__':
    rows=[json.loads(x) for x in (HERE/'fixed-96.jsonl').open()]
    z=[budget(r) for r in rows if 'stages' in r]
    (HERE/'fixed-electrical.json').write_text(json.dumps(z,indent=1)+'\n')
    for r in z:print(r['name'],r['driver_schedule']['device_pulses'],r['terminated_50_ohm'][2])
