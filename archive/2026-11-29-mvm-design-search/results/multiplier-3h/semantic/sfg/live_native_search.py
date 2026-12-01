"""Feedback-driven native-output hardware search with priced DFG and pump return."""
import json,time
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
from coherent_core_visits import test
BASE=Path(__file__).resolve().parent
DEAD=datetime.fromisoformat(json.loads((BASE.parents[1]/'campaign.json').read_text())['deadline_utc'])
RNG=np.random.default_rng(261126311)
F=BASE/'native-adaptive.jsonl'

def utility(q,mode):
    cost=(q['freshW'] if mode=='fresh' else q['same17'])
    # Part and temporal occupancy are retained separately. User target is soft.
    if mode=='guides':cost=.25*cost+2.2*(q['k']+1)
    if mode=='latency':cost=.25*cost+.35*q['visits']
    if mode=='costed_switches':cost+=100*(2*q['copies']+2*q['visits']/q['width'])/q['width']**2
    return (1+10*max(q['pair']-.09,0))**2*cost

def main():
    past=list(map(json.loads,F.read_text().splitlines())) if F.exists() else []
    RNG.random(len(past))
    with F.open('a',buffering=1) as fp:
        while datetime.now(timezone.utc)<DEAD:
            width=int(RNG.choice([32,48,64,80,96],p=[.12,.26,.27,.20,.15]));cap=int(RNG.choice([64,128,256,516]))
            if width>cap:continue
            mode=str(RNG.choice(['fresh','resident','guides','latency','costed_switches']))
            s=[r for r in past if r['width']==width and r['teeth']<=cap];parents=[]
            if s and RNG.random()<.78:
                top=sorted(s,key=lambda r:utility(r,mode))[:min(6,len(s))];a=top[int(RNG.integers(len(top)))]
                vals=[a[t] for t in ['k','l','r','copies','db','photons','terminal_eta','terminal_passes']]
                parents=[a['id']]
                change=int(RNG.integers(8))
            else:vals=[0]*8;change=-1
            axes=[[1,2,3,4,5],[a for a in [1,2,3,4] if a*width<=cap and (2*a-1)*width<=516],
                  [1,2,3],[1,2,4,8],[22.,23.,24.,25.,26.],[60000,90000,130000],[.5,.65,.8,.95],[1,2,3,4]]
            for j,grid in enumerate(axes):
                if not parents or (j==change and len(past)%6):vals[j]=RNG.choice(grid).item()
            k,l,r,d,db,bright,eta,tm=vals
            if l>len(axes[1]) or k*l>width:continue
            seed=int(RNG.integers(1e8))
            h=float(RNG.choice([.05,.1,.2,.3])) if r>1 else 0.
            cdb=float(RNG.choice([.2,.4,.8])) if d>1 else 0.
            short=float(RNG.choice([.15,.3,.6]));now=lambda:datetime.now(timezone.utc).isoformat()
            try:z=test(width,k,l,db,bright,seed,r,[h,h,h],terminal_eta=eta,term_passes=tm,cols=12,outer=10,
                       copies=d,copy_path_db=cdb,copy_pump_return_db=short)
            except (ValueError,AssertionError,FloatingPointError,OverflowError) as err:
                with (BASE/'native-adaptive-rejections.jsonl').open('a') as f:f.write(json.dumps(dict(time=now(),width=width,config=vals,seed=seed,class_name=type(err).__name__))+'\n')
                continue
            row=dict(id=len(past),time=now(),parent=parents,objective=mode,width=width,cap=cap,k=k,l=l,r=r,copies=d,
                     db=db,photons=bright,terminal_eta=eta,terminal_passes=tm,inner_loss=h,copy_path_db=cdb,short_return_db=short,
                     teeth=width*l,pump_span_bins=(2*l-1)*width,seed=seed,cold=z['fresh_everything_fj'],
                     freshW=z['fresh_W_shared_terminal_fj'],same17=z['same17_all_fj'],pair=z['pair_noisy'],
                     single=z['single_expected'],det_pair=z['pair_det'],actual_terminal=z['terminal_actual'],
                     visits=z['weight_physical_visits']+z['terminal_physical_visits'],macs_per_compute_transit=z['macs_per_physical_core_transit'])
            fp.write(json.dumps(row,allow_nan=False)+'\n');past.append(row)
            if len(past)%25==1:
                report={str(w):{md:min(candidates,key=lambda q:utility(q,md)) for md in ['fresh','resident','guides','latency']} for w in [32,48,64,80,96]
                        if (candidates:=[a for a in past if a['width']==w and a['pair']<.1])}
                f=BASE/'native-adaptive-summary.tmp';f.write_text(json.dumps(dict(utc=now(),trials=len(past),passing=report),allow_nan=False));f.replace(BASE/'native-adaptive-summary.json')
if __name__=='__main__':main()
