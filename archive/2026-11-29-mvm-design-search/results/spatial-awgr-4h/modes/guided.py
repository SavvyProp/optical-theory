"""Matched, precision-steered register search with persistently stratified widths and loss."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
from pathlib import Path
import argparse,collections,hashlib,json,math,random,time,warnings
from fixed import reference
from ring import Config,replay
from weak import HERE,END,weak,layout

def iso():return datetime.now(timezone.utc).isoformat()
def params(c):
    d=asdict(c)
    return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()[:16]
def signature(c):
    return c.modes*c.teeth,c.nsp,c.port_db,c.reads,c.slope

def draw(rng):
    n=rng.choices([48,64,96,128,192,256,384,512,768],[.02,.14,.03,.22,.03,.30,.02,.21,.03])[0]
    m=rng.choice([i for i in (1,2,3,4,6,8,12,16) if n%i==0 and 8<=n//i<=128])
    k=n//m;p=rng.choice([i for i in (1,2,4,8) if k%i==0 and n//i<=145] or [8])
    regime=rng.choices(['low','medium','high','ambitious'],[.61,.27,.075,.045])[0]
    c=reference(m,k,p,loss=regime,nsp=rng.choices([1.,1.6,2.3],[.10,.63,.27])[0],
                reads=rng.choices([1,32,96,256],[.22,.04,.70,.04])[0],route=rng.choice(['block','travel']))
    bus=rng.choices(['none','signal','idler','both'],[.28,.33,.15,.24])[0]
    B=rng.choices([1,2,3],[.68,.26,.06])[0]
    slot=rng.choice([96.,108.,120.,140.,160.])*B
    rate=rng.choice([.04,.08,.12])
    lap=c.lap_db+(slot-140.)*.299792458/2.2/10*rate
    return replace(c,common_bus=bus,tree_layer_db=rng.choice([.01,.025,.05,.075,.1]),
                gain_db=rng.uniform(23.0,29.2),trim_db=rng.uniform(-.65,.90),u_ret=rng.uniform(.74,.93),
                slope=rng.choices([.032,.008],[.82,.18])[0],pack_vectors=B,pack_pattern='uniform',slot_ps=slot,
                lap_db=lap,idler_lap_db=lap,edge_ps=rng.choice([1.5,3.]),tree_jitter=.003,
                pump_lap_db=rng.choices([1.08,2.,4.],[.76,.17,.07])[0],filter_reg=rng.choice([.03,.08,.2]),
                terminal_pad=rng.choice([1.5,3.,5.]),terminal_roll=rng.choice([1.5,2.5,4.]),
                code=rng.choice(['flat','quadratic']),guard_fit=1.,terminal_fit=rng.choice([.75,1.]),
                spacing_ghz=25.,walk_ps=0.,slices=1,steps=2,samples_per_tooth=4,min_samples=48)
def score(r,area_bias=0.):
    s,t=r['stages'];co=max(s['fj_mac'],t['fj_mac'])
    min_g=min(s['min_local_gain_db'],t['min_local_gain_db'])
    return (math.log(1+co)+max(0,s['full_rms']-.101)*60+
            max(0,t['full_rms']-.149)*31+max(0,.10-min_g)*1.8+
            max(0,r['area']-50)/75*area_bias)
def propose(rng,bank):
    base=draw(rng);group=bank[signature(base)]
    if not group or rng.random()<.38:return base,'independent'
    pop=rng.sample(group,min(12,len(group)))
    aweight=rng.choice([0.,.45,1.,2.5])
    best=min(pop,key=lambda r:score(r,aweight))
    c=Config(**best['config']);s,t=best['stages']
    g=min(s['min_local_gain_db'],t['min_local_gain_db'])
    typ=rng.choice(['trim','gain','area','tree','cadence','filters','port'])
    if typ=='trim':
        return replace(c,trim_db=max(-2.75,min(1.7,c.trim_db+(rng.uniform(.11,.28)-g)*.93))),'gain-error feedback'
    if typ=='gain':
        delta=rng.uniform(-1.6,1.6)
        return replace(c,gain_db=max(20.,min(29.65,c.gain_db+delta)),trim_db=max(-1.8,min(1.5,c.trim_db+(.15-g)*.52))), 'pump vs ASE'
    if typ=='area':return replace(c,modes=base.modes,teeth=base.teeth,parallel=base.parallel,common_bus=base.common_bus,route=base.route),'register allocation'
    if typ=='tree':return replace(c,common_bus=base.common_bus,tree_layer_db=base.tree_layer_db,route=base.route),'passive combination'
    if typ=='cadence':return replace(c,pack_vectors=base.pack_vectors,slot_ps=base.slot_ps,lap_db=base.lap_db,idler_lap_db=base.idler_lap_db),'calendar and length'
    if typ=='filters':return replace(c,terminal_pad=base.terminal_pad,terminal_roll=base.terminal_roll,filter_reg=base.filter_reg,edge_ps=base.edge_ps,code=base.code),'boundary correction'
    return replace(c,pump_lap_db=base.pump_lap_db,u_ret=base.u_ret),'pump return'

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',default='guided');ap.add_argument('--until',type=float,default=END);ap.add_argument('--limit',type=int);a=ap.parse_args()
    path=HERE/(a.out+'.jsonl');stat=HERE/(a.out+'-status.json');seen=set();bank=collections.defaultdict(list);errs=0;i=0;loaded=0
    if path.exists():
        for l in path.open():
            if not l.endswith('\n'):continue
            r=json.loads(l);i+=1;seen.add(r['id'])
            if 'stages' in r:bank[signature(Config(**r['config']))].append(r);loaded+=1
    rng=random.Random(899139+i);begin=iso()
    def save(done):
        temp=stat.with_suffix('.tmp');temp.write_text(json.dumps(dict(started=begin,last_utc=iso(),trials=i,loaded=loaded,active_strata=len(bank),errors=errs,done=done,deadline=a.until)));temp.replace(stat)
    with path.open('a',buffering=1) as fp:
        while time.time()<a.until and (a.limit is None or i<a.limit) and not (HERE/(a.out+'.stop')).exists():
            c,reason=propose(rng,bank);uid=params(c)
            if uid in seen:continue
            seen.add(uid);r=dict(id=uid,trial=i,utc=iso(),reason=reason,config=asdict(c))
            try:
                z=weak(r['config']);r['weak_fj']=z['fj_mac']
                if z['fj_mac']>55 or c.modes*c.teeth/c.parallel>144:
                    r['disposition']='weak high-drive screen'
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore',RuntimeWarning);q=replay(c,91172,5,1)
                    if 'failed' in q:r['disposition']=q['failed']
                    else:
                        vals=[v for st in q['stages'] for v in st.values()]
                        if not all(math.isfinite(v) for v in vals):raise ValueError('nonfinite output metrics')
                        r.update(stages=q['stages'],area=q['site_delay_facet_mm2'],rate=q['rate_gvec_s'],tops=q['tops'],
                             n=c.modes*c.teeth,disposition='two independent programmed stages, 5 fresh vectors')
                        r['score']=score(r);bank[signature(c)].append(r);loaded+=1
            except (ValueError,ArithmeticError,MemoryError) as exc:r['disposition']=str(exc);errs+=1
            i+=1;fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
            if i%12==0 or i<=1:save(False)
    save(True)
if __name__=='__main__':main()
