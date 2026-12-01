"""Seeded adaptive material-matched search on the real pulse ports."""
import json
import numpy as np
from type0_port import PairedCRT,HERE,config,run

def candidate(rng):
    f=float(rng.choice([25,33.333,40,50]))
    ll=float(rng.choice([3.5,4.,4.5,5.,6.,7.,9.]))
    g=float(rng.choice([28,28.75,29.25,29.6,29.9]))
    br=int(rng.choice([95000,130000,155000,180000,230000]))
    u=float(rng.choice([.67,.75,.80,.84]))
    pg=float(rng.choice([0,.035,.065,.12]))
    name=str(rng.choice(['qpm12','mirror-apodized']))
    return dict(pitch=f,length_mm=ll,gain_db=g,bright=br,ret=u,guard=pg,shape=name)

def evaluate(c0,seed,ncalls=3,streams=2,heldout=False):
    f=c0['pitch'];ll=c0['length_mm']
    d=dict(profile=c0['shape'],length_mm=ll,extra_walk=(.164-3.75034/21)*ll,intrinsic_shg21=20.44*2.1**2,
        native_db_cm=.76,high_db_cm=.69,phase_error=.002,mult=2 if c0['shape']=='mirror-apodized' else 3)
    c=config(f,d,seed,calls=ncalls,streams=streams)
    c.update(gain_db=c0['gain_db'],bright=c0['bright'],u_ret=c0['ret'],pump_guard=c0['guard'],kind=c0.get('kind','dense'))
    if heldout:c['device_model']['mult']+=1
    out=run(c,PairedCRT)
    return dict(trial=c0,seed=seed,full=c,result=out)

def objective(v):
    r=v['result']
    return r['fj_per_mac']+100*max(0,r['rms']-.12)+8*max(0,-.3-r['min_gain_db'])

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('scout','validate'))
    ap.add_argument('--freeze-at',type=int,default=24,help='Number of completed search trials used to select held-out configurations.')
    opt=ap.parse_args()
    rng=np.random.default_rng(60445)
    if opt.stage=='scout':
        with (HERE/'material-scout.jsonl').open('w') as fh:
            previous=[]
            for j in range(90):
                c=candidate(rng)
                if j>=12 and j%3:
                    order=sorted(previous,key=objective)[:4]
                    elite=order[int(rng.integers(len(order)))]['trial'].copy()
                    for k in rng.choice(list(elite),size=2,replace=False):elite[k]=c[k]
                    c=elite
                v=evaluate(c,636)
                previous.append(v);fh.write(json.dumps(v,allow_nan=False)+'\n');fh.flush()
    else:
        data=[json.loads(s) for s in (HERE/'material-scout.jsonl').read_text().splitlines()]
        if len(data)<opt.freeze_at: raise ValueError('Complete the specified number of scout rows before validation.')
        ordered=sorted(data[:opt.freeze_at],key=objective)
        chosen=[]
        for a in ordered:
            if a['trial'] not in chosen:chosen.append(a['trial'])
            if len(chosen)==3:break
        with (HERE/'material-validation.jsonl').open('w') as fh:
            for c in chosen:
                for seed,kind in [(8893,'dense'),(9714,'dense'),(24286,'permutation'),(98188,'rank-one')]:
                    v=evaluate(dict(c,kind=kind),seed,ncalls=6,heldout=True)
                    fh.write(json.dumps(v,allow_nan=False)+'\n');fh.flush()
