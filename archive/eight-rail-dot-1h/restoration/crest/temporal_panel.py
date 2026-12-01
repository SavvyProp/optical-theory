"""Frozen space-time Walsh validation on held-out matrices and operating envelopes."""
from experiments import write,HERE
from physics import RingBank
import argparse, json
from datetime import datetime,timezone
from dataclasses import asdict

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=3);p.add_argument('--name',default='space-time');a=p.parse_args()
    banks={'plain':RingBank(), 'spatial':RingBank(rail_mix=True)}
    for seq in [(1,1,1),(1,2,2),(1,2,4),(2,4,8),(4,8,16)]:
        for side in [False,True]:
            banks[f'{seq}-'+('both' if side else 'output')]=RingBank(rail_delay_bins=seq,input_decoder=side)
    (HERE/(a.name+'-frozen.json')).write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
         configurations={k:asdict(b) for k,b in banks.items()},seeds=[354893,814723]),indent=2)+'\n')
    cases=[]
    # Common high-priority holdout seeds and concentration boundary first.
    for seed in [354893,814723]:
        for b in banks.values():
            for stress,f,coord in [('dense',0.,64),('focus',.04,64),('focus',1.,64),('hidden',1.,64),
                                    ('focus',1.,0),('focus-rail',1.,64)]:
                cases.append((b,seed,6,stress,f,coord))
    for b in [banks['plain'],banks['spatial'],banks['(1, 2, 2)-both'],banks['(1, 2, 4)-both']]:
        for seed in [354893,814723]:
            for f in [0.,.002,.005,.01,.02,.08,.16,.4]:
                cases.append((b,seed,6,'focus',f,64))
    write(HERE/(a.name+'.csv'),cases,a.workers)

if __name__=='__main__':main()
