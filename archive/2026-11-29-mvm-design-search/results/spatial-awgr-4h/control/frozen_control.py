"""Predeclare single-native-port reference settings and test independently prepared dense matrices."""
import argparse
from datetime import datetime,timezone
import json
import math
from pathlib import Path
import numpy as np
from tune import HERE,replay
from qualify import CRT,make_matrix

def fresh(c,seed,calls):
    c=dict(c,reads=1)
    rng=np.random.default_rng(seed);n=c.get('width',64)
    stages=[CRT(dict(c,device=seed+127*j,seed=seed)) for j in range(2)]
    state=[np.full(1,min(c.get('cap_db',30),c['gain_db']+c.get('trim_db',.22))*math.log(10)/10) for _ in stages]
    data=[[],[]]
    for _ in range(calls):
        w=[make_matrix(rng,n,'dense') for _ in stages]
        x=rng.uniform(-math.sqrt(3),math.sqrt(3),(1,n))
        field=stages[0].encode(x)
        for h,(z,W) in enumerate(zip(stages,w)):
            z.program(W);native=np.fft.fft(field[:,z.sl])[:,z.grid]/z.fs
            local=z.encode(native.conj()@W.T);x=x@W.T;ref=z.encode(x)
            raw,ret,st=z.flow(field,rng,return_data=None)
            field,state[h],amp,ase=z.amplify(raw,state[h],rng,True)
            num,den,_=z.scores(field,ref)
            v=local[:,z.window];o=z.clean[:,z.window]
            gain=20*math.log10(max(1e-15,abs(np.vdot(v,o))/np.vdot(v,v).real))
            data[h].append([num,den,gain,st['pump_pj'],amp,ase])
    rows=[]
    for d in data:
        a=np.array(d);cost=a[:,3:].mean(axis=0)
        rows.append(dict(full_rms=math.sqrt(a[:,0].sum()/a[:,1].sum()),min_local_gain_db=a[:,2].min(),
                 pump_pj=cost[0],soa_pj=cost[1],ase_pj=cost[2],pj_per_vector=cost.sum(),fj_per_mac=cost.sum()*1000/n**2))
    return dict(config=c,seed=seed,calls=calls,independent_matrices_per_stage=calls,stages=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('--label',default='pilot');p.add_argument('--seeds',type=int,nargs='+',default=[700351,628261,357241]);a=p.parse_args()
    plan=HERE/(a.label+'-control-settings.json')
    if not plan.exists():
        pop={}
        for row in map(json.loads,(HERE/'matched-trials.jsonl').open()):
            k=row['scenario']
            if row['phase']=='search' and (k not in pop or row['score']<pop[k]['score']):
                pop[k]={n:row[n] for n in ['score','config','trial']}
        plan.write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),scenarios=pop),indent=1)+'\n')
    settings=json.loads(plan.read_text())['scenarios']
    out=HERE/(a.label+'-singleport-control.jsonl')
    seen={(r['scenario'],r['seed']) for r in map(json.loads,out.open())} if out.exists() else set()
    with out.open('a',buffering=1) as fp:
        for seed in a.seeds:
            for k,v in settings.items():
                if (k,seed) in seen:continue
                r=fresh(v['config'],seed,24) if k=='fresh-weights' else replay(v['config'],seed=seed,calls=96,streams=1)
                fp.write(json.dumps(dict(scenario=k,seed=seed,result=r,utc=datetime.now(timezone.utc).isoformat()),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
