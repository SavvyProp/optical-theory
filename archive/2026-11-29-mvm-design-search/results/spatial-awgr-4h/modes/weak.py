"""Closed-form weak-field program and hardware screen for native combs on a spatial ring."""
import argparse
import json
import math
from pathlib import Path
import random
import time
from datetime import datetime, timezone
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "models"))
from multiplier_area import fixed_area_metrics, site_prices

HPJ = 6.62607015e-34 * 299792458 / 1.54e-6 * 1e12
END = datetime.fromisoformat("2026-11-28T10:09:03+00:00").timestamp()

def ranges(m, k, p, slot, exchange):
    visits = m*k//p
    tours = m if m > 1 else 0
    # Charge one clear slot and a full launch reserve per spatial group.
    # Active interactions run on successive laps. The reserve is placed
    # after the last read so an idler never gains an unmodeled empty lap.
    return visits, visits + tours*exchange + 1, k//p

def layout(c):
    m, k, p = c['modes'], c['teeth'], c['parallel']
    slot = c.get('slot_ps', 200.)
    travel = c.get('route') == 'travel'
    visits, slots, inner = ranges(m,k,p,slot,0 if travel else c.get('exchange_slots',1))
    pack = c.get('pack_vectors',1)
    pattern=c.get('pack_pattern','burst')
    if pattern not in ('burst','uniform'):raise ValueError('Unknown vector calendar')
    reserved=slots
    if pattern=='uniform':
        while math.gcd(slots,pack)!=1:slots+=1
    T=1000/c.get('spacing_ghz',25.)
    edge=c.get('read_gate_ps',0.);margin=c.get('read_margin_ps',0.)
    rotor=c.get('temporal_rotor',False)
    need=(T+2*margin if rotor else max(2*T,T+2*margin))+max(12.,2*edge)
    if pack<1 or slot/pack < need:
        raise ValueError('return slot overlaps the payload and its guard')
    guides = m*p
    base=site_prices()
    bs=c.get('common_bus') in ('signal','both') and p>1
    bi=c.get('common_bus') in ('idler','both') and p>1
    signal_rails=m if bs else guides
    idler_rails=m if bi else guides
    # Two signal entrances at each guide (local loop and neighbour), common
    # idler loop, plus reservoir-side guard and dump. All 2x2 switches.
    counts = dict(ppln=guides, triplexer=2*guides,
                  eo_gate_including_guard_and_register_selectors=(1 if travel else 3)*signal_rails+idler_rails+2*m,
                  carrier_trim=2*guides, local_couplers=(2+int(bs)+int(bi))*m*(p-1)+m,
                  mode_and_band_filter=m, gain_die=m)
    paired=c.get('paired_return',False)
    dualtree=c.get('dual_mode_tree',False)
    if paired:
        if travel or (not (bs and bi) if dualtree else (bs or bi)):
            raise ValueError('Dual-mode return requires a compatible local arm bank')
        counts['eo_gate_including_guard_and_register_selectors']+=m-idler_rails
        if dualtree:
            # Two polarization-insensitive trees serve the two low fields.
            counts['local_couplers']-=2*m*(p-1)
    if c.get('guard_device')=='passive':
        counts['eo_gate_including_guard_and_register_selectors']-=m
        counts['local_couplers']+=m
    if rotor:
        counts['eo_gate_including_guard_and_register_selectors']+=2*guides+2*m*(p-1)-m
    mid=c.get('mid_gain_db',0.)>0
    if mid:
        counts['gain_die']+=idler_rails
        counts['mode_and_band_filter']+=idler_rails
        counts['eo_gate_including_guard_and_register_selectors']+=2*idler_rails
    bypass_rails=sum(float(c.get(key,1.))<1. for key in ('signal_tap','idler_tap'))
    counts['local_couplers']+=2*guides*bypass_rails
    counts['carrier_trim']+=guides*bypass_rails
    soa_group=c.get('soa_group',1)
    if soa_group>1:
        if soa_group not in (2,4,8) or m%soa_group:raise ValueError('Invalid shared SOA grouping')
        banks=m//soa_group
        counts['gain_die']-=m-banks
        counts['mode_and_band_filter']-=m-banks
        counts['eo_gate_including_guard_and_register_selectors']+=2*banks*(soa_group-1)
    gate_len=c.get('gate_mm',4.)
    prices=dict(base);prices['eo_gate_including_guard_and_register_selectors'] *= gate_len/4.
    prices['ppln']*=c.get('ppln_mm',5.)/5.
    sites=sum(prices[key]*count for key,count in counts.items())
    if dualtree:sites+=.5*2*m*(p-1)*prices['local_couplers']
    length=slot*.299792458/c.get('group_index',2.2)
    rail=c.get('pitch_mm',.035)
    # Dual register paths and one shared T prehistory per native input.
    # Physical guide and active-gate length use the same paths and cannot
    # also be charged to dedicated passive waveguide delay.
    active_mm=gate_len+c.get('ppln_mm',5.)+c.get('passive_in_mm',.5)
    if active_mm>length:
        raise ValueError('slot shorter than physical guide path')
    if mid and active_mm+2*gate_len+4.>length:raise ValueError('Mid-amplifier detour does not fit within one slot')
    register_rails=signal_rails+(0 if paired else idler_rails)
    passive_mm=register_rails*(length-active_mm) + m*(1000/c.get('spacing_ghz',25.))*.299792458/2.2
    delta_branch=(p-1)/(p if travel else k)*T*.299792458/2.2
    if not bs:passive_mm+=.5*guides*delta_branch
    if rotor:
        # The two choices in each temporal switch differ by a full period.
        # The input copy is used once per nonzero branch code.
        passive_mm-=m*T*.299792458/2.2+.5*guides*delta_branch
        passive_mm+=(guides+m*(p-1))*T*.299792458/2.2
    if c.get('route')=='serpentine':
        if m%2:raise ValueError('Alternating fixed-delay sites require an even ring')
        passive_mm+=m/2*(1-p/k)*T*.299792458/2.2
    if bs:
        # Inverse branch retimings re-register the signal. Use real positive
        # arm delays for both signs by giving every arm the same total delay.
        dmax=delta_branch
        if active_mm+dmax>length:raise ValueError('Arm alignment does not fit within one slot')
        if dualtree:passive_mm+=(guides-m)*c.get('dual_delay_mm',0.)+m/2*dmax
        else:passive_mm+=guides*dmax
    passive_mm+=guides*bypass_rails*c.get('ppln_mm',5.)
    if soa_group>1:
        # One delay bank before the input tree, one after the output tree:
        # each native mode must return to the same common temporal alignment.
        passive_mm+=m*(soa_group-1)*c.get('tdm_gap_ps',80.)*.299792458/2.2
    delay=passive_mm*rail
    facets=2*guides*c.get('facet_mm2',.04)
    signal_open_ps=(T if rotor else 2*T)+2*margin
    idler_open_ps=T+2*margin
    gate_ps=2*signal_rails*signal_open_ps+idler_rails*idler_open_ps+m*idler_open_ps
    if paired:gate_ps+=(m-idler_rails)*idler_open_ps
    if c.get('guard_device')!='passive' and not rotor:gate_ps+=m*T
    if rotor:
        n=c.get('rotor_step',0) or (k//2-1 if k>=4 else 1)
        gate_ps+=2*guides*(visits-1)*T*n/k+m*(p-1)*T
    if mid:gate_ps+=2*idler_rails*idler_open_ps
    if not travel and m>1:gate_ps+=2*signal_rails*(m-1)*signal_open_ps
    if soa_group>1:gate_ps+=m*math.log2(soa_group)*idler_open_ps
    return dict(site_mm2=sites,delay_mm2=delay,facets_mm2=facets,
                counted_area_mm2=sites+delay+facets,area_complete=False,
                components=counts,external_pump_fibers=2*guides,nonlinear_guides=guides,
                slot_ps=slot,slots=slots,visits_per_guide=visits,
                issue_ns=slots*slot/1000/(pack if pattern=='uniform' else 1),
                rate_gvec_s=1000*pack/(slots*slot),batch_ns=slots*slot/1000,
                additional_empty_slots=slots-reserved,uniform_output=pack==1 or pattern=='uniform',
                clock_convention='successive nonlinear visits; all unoccupied reserve slots after extraction',
                vectors_per_batch=pack,micro_slot_ps=slot/pack,
                sum_terminated_gate_open_ps=gate_ps,
                awgr_radices=[],route=('Passive unidirectional path between successive guide sites' if travel else
                                       'Adjacent 2x2 exchange and cyclic hardwired neighbour links'),
                omissions=['exclusive inter-site routing and crossings','electrical drivers and thermal spacing','bend margins and routed facet fanout'])

def weak(c):
    m,k,p=c['modes'],c['teeth'],c['parallel']
    n=m*k; a=layout(c);V=a['visits_per_guide'];G=10**(c['gain_db']/10)
    returns=10**(-c['pump_lap_db']/20)
    u=c['u_ret'];read=c['reads']
    freshto=1 if read==1 else (1+(read-1)*(1-u*returns)**2)/((1-u*u)*read)
    g=c['lap_db']; gi=c.get('idler_lap_db',g); e=c.get('exchange_db',0)
    ts,ti=c.get('signal_tap',1.),c.get('idler_tap',1.)
    ac=10**(-c.get('active_db',0.)/20);bc=10**(-c.get('bypass_db',.025)/20)
    g-=20*math.log10(ts*ac+(1-ts)*bc);gi-=20*math.log10(ti*ac+(1-ti)*bc)
    if c.get('common_bus') in ('signal','both'):g+=2*c.get('tree_layer_db',.025)*math.ceil(math.log2(p))
    if c.get('common_bus') in ('idler','both'):gi+=2*c.get('tree_layer_db',.025)*math.ceil(math.log2(p))
    if c.get('mid_gain_db',0.)>0:gi+=c.get('mid_bypass_db',.04)
    if c.get('route')=='travel':g+=c.get('link_db',.03) if m>1 else 0.;e=0
    mid_db=c.get('mid_gain_db',0.)
    boost=(mid_db-c.get('mid_insert_db',.8)+c.get('mid_bypass_db',.04)) if mid_db else 0.
    l=p**2*n/k/(ts*ti*ac**2) * sum(10**((c['port_db']+t*g+(V-1-t)*gi+(t//(k//p))*e-(boost if t<V//2 else 0.))/10) for t in range(V))/V
    layers=math.log2(c.get('soa_group',1));mux=layers*c.get('tdm_loss_db',.15)
    l*=10**(2*mux/10)
    slope=c['slope']*c.get('spacing_ghz',25)/25
    pump=(4 if c.get('guard_device')=='passive' else 2)*l/(G*slope*.25)*freshto
    amp=n*HPJ*(c['bright']*10**(mux/10)*(1-1/G)+(G-1)*c.get('nsp',1.))/0.121
    return dict(fj_mac=(pump+amp)*1000/n**2, pump_pj=pump,soa_pj=amp,guide_transits=V*m*p,
                ase_native_rms=math.sqrt((G-1)*c.get('nsp',1.)/c['bright']),
                **fixed_area_metrics(n*n,a['rate_gvec_s'],a['counted_area_mm2'],area_complete=False),
                area=a['counted_area_mm2'])

def search():
    rng=random.Random(472803);dest=HERE/'weak-status.json'
    if dest.exists():
        old=json.loads(dest.read_text());count=old['trials'];best=old['leaders']
    else:count=0;best={}
    since=time.monotonic();rng.seed(472803+count)
    while time.time()<END:
        k=rng.choice([8,12,16,20,24,32,40,48,64,80,96,128])
        m=rng.choice([1,2,3,4,5,6,7,8,10,12,16])
        p=rng.choice([i for i in [1,2,3,4,6,8] if k%i==0])
        loss=rng.choice([(.8,.08,.10),(1.4,.15,.20),(2.5,.30,.35),(3.9,.60,.60)])
        c=dict(modes=m,teeth=k,parallel=p,port_db=loss[0],lap_db=loss[1],exchange_db=loss[2],
               reads=rng.choice([1,8,32,96,256]),u_ret=rng.uniform(.65,.96),pump_lap_db=rng.choice([1.08,2.,4.,6.]),
               gain_db=rng.uniform(19,29.7),bright=rng.choice([90000,140000,180000,260000]),
               slope=rng.choice([.008,.032]),spacing_ghz=25.,slot_ps=rng.choice([140.,160.,200.,240.]),
               gate_mm=rng.choice([1.9,4.]),pitch_mm=rng.choice([.025,.035,.065]))
        r=weak(c);count+=1
        key=f"{loss[0]}-{c['slope']}-{c['reads']}-{c['pump_lap_db']}-{c['bright']}"
        for budget in [50,100]:
            if r['area']<=budget and r['ase_native_rms']<.08:
                for objective,score in [('width',[-m*k,r['fj_mac']]),('energy',[r['fj_mac'],-m*k]),('density',[-r['useful_tops_per_mm2'],r['fj_mac']])]:
                    tag=f'{key}-{budget}-{objective}'
                    if tag not in best or score<best[tag]['score']:
                        best[tag]=dict(score=score,c=c,fj_mac=r['fj_mac'],useful_tops_per_mm2=r['useful_tops_per_mm2'],area=r['area'])
        if time.monotonic()-since>30 or count==1:
            report=dict(trials=count,update=datetime.now(timezone.utc).isoformat(),leaders=best)
            temp=dest.with_suffix('.tmp'); temp.write_text(json.dumps(report,separators=(',',':')));temp.replace(dest);since=time.monotonic()
        time.sleep(.075)
    dest.write_text(json.dumps(dict(trials=count,update=datetime.now(timezone.utc).isoformat(),leaders=best),separators=(',',':')))

if __name__=='__main__': search()
