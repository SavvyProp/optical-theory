"""Time-bounded evolutionary search over closed-band BS-FWM architectures."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

from bs_modes import ROOT
from propagate import full

CAMPAIGN=ROOT.parent.parent/'campaign.json'
SHAPES=[(6,9),(8,5),(8,12),(12,8),(12,15),(16,8),(16,16),(20,12),(24,12)]
CONTRAST=[.28,.36,.45,.55,.65,.75,.85,.92]
DETUNE=[0.,.25,1.,2.,4.,8.,12.,16.,24.,32.]
BLOCKS=[1,2,3,4]
GUARDS=[0,2,4,8]
PROFILES=['nearest','linear','quadratic']
LAYOUT=['coarse_input','coarse_output']
PI2=.30
RES=(1+16*(1-.99*10**(-.8/10)))/17


def utc():return datetime.now(timezone.utc).isoformat()


def objective(v):
    a,d=v['first'],v['second'];n,m,b=v['n'],v['m'],v['b']
    def avg(q):return (q(a)+q(d))/2
    diss=avg(lambda z:z['q_fj_mac_at_pi2_1pj'])*PI2; bias=avg(lambda z:z['amplifier_fj_mac'])
    gain=max(a['gain_db'],d['gain_db']);span=max(a['grid_span_thz'],d['grid_span_thz'])
    parts=a['branches']+d['branches'];max_teeth=max(n,m)*b
    return dict(fresh=diss+bias,res17=diss*RES+bias,gain=gain,span=span,teeth=max_teeth,parts=parts,
       basis=v['basis_pair'],independent=v['independent_columns_pair'],null=v['worst_row_cancellation_error'],
       worst_useful_fraction=min(a['useful_idler_fraction'],d['useful_idler_fraction']),
       accepted=bool(v['basis_pair']<=.1 and v['independent_columns_pair']<=.1 and gain<=20 and span<=6.5 and max_teeth<=256))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seconds',type=float);parser.add_argument('--output',type=Path,default=ROOT)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=True)
    deadline=datetime.fromisoformat(json.loads(CAMPAIGN.read_text())['deadline_utc']).timestamp()
    cut=min(time.time()+args.seconds,deadline) if args.seconds else deadline
    fname=out/'search-trials.jsonl'; seen=set();rng=random.Random(26112603)
    knobs={'shape':SHAPES,'layout':LAYOUT,'b':BLOCKS,'guard':GUARDS,'c':CONTRAST,'detune':DETUNE,'profile':PROFILES,'iters':[2,4,7],'complex_w':[False,True]}
    elites={};count=0;passes=0; active=0.;best={};start=utc()
    def add(t):
        nonlocal count,passes
        cfg=t['config']; met=t['metrics'];count+=1;passes+=met['accepted']
        key=tuple(cfg['shape']);penalty=(max(0,met['basis']-.075)*50+max(0,met['null']-.04)*15+max(0,met['gain']-19)*2)
        score=met['fresh']/50+met['res17']/25+met['parts']/30+penalty
        bucket=elites.setdefault(key,[])
        bucket.append((score,count,cfg));bucket.sort(key=lambda q:q[:2]);del bucket[8:]
        if met['accepted']:
            for mode in ('fresh','res17'):
                k=str(key)+mode
                if k not in best or met[mode]<best[k]['metrics'][mode]:best[k]=t
    if fname.exists():
        for line in fname.open():
            t=json.loads(line);seen.add(json.dumps(t['config'],sort_keys=True));add(t)
    with fname.open('a',buffering=1) as f:
        while time.time()<cut:
            mark=time.time();paramset=None; origin="explore"
            for attempt in range(200):
                if elites and rng.random()<.59:
                    choices=list(elites);key=rng.choice(choices);base=rng.choice(elites[key])[2]
                    config=base.copy();origin='mutate'
                    for k in rng.sample(list(knobs),rng.choice([1,2,2,3])):
                        config[k]=rng.choice(knobs[k])
                else:
                    config={k:rng.choice(opts) for k,opts in knobs.items()};origin='explore'
                config['shape']=list(config['shape'])
                enc=json.dumps(config,sort_keys=True)
                if enc not in seen:paramset=config;break
            if paramset is None:continue
            seen.add(enc);cfg=paramset.copy();n,m=cfg.pop('shape')
            # Different matrix draws for repeated geometries; hold 17 input
            # columns out of all compilations. Elite mutations sharing W make
            # design improvement comparisons more meaningful.
            seed=26112603+((n*100+m)*13)%997
            v=full(n,m,seed=seed,**cfg);met=objective(v);active+=time.time()-mark
            t=dict(ordinal=count+1,utc=utc(),operation=origin,config=paramset,seed=seed,metrics=met)
            f.write(json.dumps(t,separators=(',',':'),allow_nan=False)+'\n');add(t)
            state=dict(started_utc=start,updated_utc=utc(),deadline_utc=datetime.fromtimestamp(cut,timezone.utc).isoformat(),
                       status='running',trials=count,eligible=passes,model='phase-resolved finite-comb unitary; undepleted; 0.30 pJ pi/2 sensitivity, no facility validation',best=best)
            tmp=out/'search-status.tmp';tmp.write_text(json.dumps(state,separators=(',',':'),allow_nan=False)+'\n');tmp.replace(out/'search-status.json')
            # Avoid saturating the shared campaign machine on tiny eigensystems.
            # Every new proposal runs a genuine matrix compile and optical propagation.
            time.sleep(max(0.,min(1.0-(time.time()-mark),cut-time.time())))
    status=out/'search-status.json'
    if status.exists():
        state=json.loads(status.read_text());state.update(status='complete',ended_utc=utc(),active_compute_seconds=active)
        tmp=out/'search-status.tmp';tmp.write_text(json.dumps(state,separators=(',',':'))+'\n');tmp.replace(status)
if __name__=='__main__':main()
