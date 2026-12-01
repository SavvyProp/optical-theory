"""Time-bounded feedback search of native multi-WDM registered nonlinear operating points."""
from datetime import datetime,timezone
from dataclasses import asdict,replace
from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import warnings
from ring import Config,replay
from weak import END,HERE,weak

def ut():return datetime.now(timezone.utc).isoformat()
def save(path,obj):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(obj,separators=(',',':'),allow_nan=False));temp.replace(path)
def read_configs(fp):
    return json.loads(fp.read_text()) if fp.exists() else {}
def propose(rng, history):
    modes=rng.choice([1,2,3,4,6,8,12,16])
    teeth=rng.choice([8,12,16,24,32,48,64])
    if modes*teeth>384 or modes*teeth<16: modes=rng.choice([2,4])
    n=modes*teeth;p=rng.choice([p for p in (1,2,3,4,6,8) if teeth%p==0])
    loss=rng.choices(['low','medium','high','ambitious'],[.45,.35,.10,.10])[0]
    port,lap,exchange={'low':(1.4,.15,.20),'medium':(2.5,.30,.35),'high':(3.9,.60,.6),'ambitious':(.8,.08,.10)}[loss]
    draw=dict(modes=modes,teeth=teeth,parallel=p,port_db=port,lap_db=lap,idler_lap_db=lap,
              exchange_db=exchange,reads=rng.choices([1,32,96,256],[.12,.08,.72,.08])[0],
              gain_db=rng.uniform(22,29.75),trim_db=rng.uniform(.05,1.2),bright=rng.choice([100000,140000,180000,180000,220000,300000]),
              u_ret=rng.uniform(.66,.94),nsp=rng.choices([1.,1.58],[.75,.25])[0],
              pump_lap_db=rng.choices([1.08,2.5,6.],[.78,.12,.1])[0],slope=rng.choices([.032,.008],[.80,.2])[0],
              slot_ps=rng.choice([140.,160.,200.,240.]),gate_mm=rng.choice([1.9,4.]),pitch_mm=.035,
              terminal_pad=rng.uniform(1.0,5.),terminal_roll=rng.uniform(1.5,3.5),code=rng.choice(['flat','quadratic']),
              isolation_db=rng.choices([40.,46.,52.],[.25,.53,.22])[0],edge_ps=rng.choices([1.5,3.,5.],[.65,.25,.10])[0],
              samples_per_tooth=4,min_samples=48,steps=2,delay_jitter_fs=rng.choice([0.,3.,5.]))
    draw.update(route=rng.choice(['block','travel']),link_db=rng.choice([.015,.03,.06,.12]),
                guard_fit=rng.choice([0.,.65,1.]),terminal_fit=rng.choice([0.,.65,1.]),
                filter_reg=rng.choice([.03,.10,.25]),spill_reg=rng.choice([.1,.35]),
                terminal_pad=rng.choice([1.,2.,4.]),terminal_roll=rng.choice([2.,3.]))
    if rng.random()<.25:
        # Price a fractional tap only against an explicitly lossy PPLN arm.
        # The un-tapped passive inter-device part is common for the comparison.
        active=lap*.72
        draw.update(lap_db=lap-active,idler_lap_db=lap-active,active_db=active,
                    signal_tap=rng.choice([.20,.45,.70,1.]),idler_tap=rng.choice([.25,.55,1.]),
                    bypass_db=rng.choice([.015,.03,.06]))
    # Local mutations alternate between energy, measured gain/precision and
    # installed-area objectives. Preserve independent exploratory candidates.
    if history and rng.random()<.64:
        population=rng.sample(history,min(35,len(history)))
        pooltype=rng.choice(['unconstrained','area50','area100','wide','dense'])
        area={'area50':50,'area100':100}.get(pooltype,10000)
        chosen=min(population,key=lambda r:r['score']+max(0,r['area']/area-1)*5.+
                       (70/r['n'] if pooltype=='wide' else 0)+(0.05/max(1e-5,r['density']) if pooltype=='dense' else 0))
        parent=chosen['config'].copy()
        axes=rng.choice([['gain_db','trim_db','u_ret'],['bright','gain_db','trim_db'],['parallel','slot_ps','gate_mm'],
                         ['terminal_pad','terminal_roll','code','edge_ps'],['isolation_db','u_ret','delay_jitter_fs'],
                         ['modes','teeth','parallel'],['slope','pump_lap_db','reads'],['route','link_db','gate_mm'],
                         ['guard_fit','terminal_fit','filter_reg','spill_reg'],
                         ['lap_db','idler_lap_db','active_db','signal_tap','idler_tap','bypass_db','port_db','exchange_db']])
        for k in axes:parent[k]=draw.get(k,getattr(Config(),k))
        if parent['teeth']%parent['parallel']:parent['parallel']=1
        draw=parent
    return Config(**draw)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--until',type=float,default=END);parser.add_argument('--out',default='loaded-search');parser.add_argument('--limit',type=int);a=parser.parse_args()
    path=HERE/(a.out+'.jsonl');status=HERE/(a.out+'-status.json');i=0;history=[];seen=set();errors=0
    if path.exists():
        with path.open() as fp:
            for line in fp:
                if not line.endswith('\n'):continue
                r=json.loads(line);i+=1;seen.add(r['id'])
                if 'score' in r:history.append(r)
    start=ut();rng=random.Random(271828+i)
    with path.open('a',buffering=1) as fp:
        while time.time()<a.until and (a.limit is None or i<a.limit) and not (HERE/(a.out+'.stop')).exists():
            c=propose(rng,history);d=asdict(c)
            digest=hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()[:16]
            if digest in seen:continue
            seen.add(digest)
            r=dict(id=digest,trial=i,utc=ut(),config=d)
            try:
                w=weak(d);r['weak_fj']=w['fj_mac']
                # Beyond this high-drive regime a weakly compiled inverse often
                # diverges. Keep count and report the screen explicitly.
                if w['fj_mac']>45 or c.modes*c.teeth/c.parallel>115 or c.modes*c.parallel*c.teeth>1536:
                    r['disposition']='weak high-drive or finite pilot workspace'
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore',RuntimeWarning)
                        z=replay(c,17371,4,1)
                    if 'failed' in z:r['disposition']=z['failed']
                    else:
                        s1,s2=z['stages'];r.update(stages=z['stages'],n=c.modes*c.teeth,area=z['site_delay_facet_mm2'],tops=z['tops'],
                            density=z['tops']/z['site_delay_facet_mm2'],rate=z['rate_gvec_s'])
                        cost=max(s1['fj_mac'],s2['fj_mac'])
                        penalty=(max(0,s1['full_rms']-.105)*32+max(0,s2['full_rms']-.155)*12
                                 +max(0,-.10-min(s1['min_gain_db'],s2['min_local_gain_db']))*2)
                        r['score']=math.log1p(cost)+penalty
                        r['disposition']='two-stage loaded screen'
                        history.append(r)
            except (ValueError,ArithmeticError,FloatingPointError) as exc:
                r['disposition']='error';r['reason']=repr(exc);errors+=1
            i+=1;fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
            if i%12==0 or i==1:
                save(status,dict(started=start,updated=ut(),last_trial=r['id'],rows=i,screened=len(history),errors=errors,deadline=a.until,ended=False))
    save(status,dict(started=start,updated=ut(),rows=i,screened=len(history),errors=errors,deadline=a.until,ended=True))
if __name__=='__main__':main()
