"""Compare physical shuffles with static local fanout at fixed 128 useful coordinates and identical tooth budget."""
from dataclasses import replace
from itertools import product
import argparse
import json
import time
from datetime import datetime,timezone
from stationary_edge import HERE,OPA,setup,measure

def main():
    p=argparse.ArgumentParser();p.add_argument('--name',default='lane-comparison');p.add_argument('--calls',type=int,default=16)
    p.add_argument('--pitch',type=float,default=25.);p.add_argument('--seeds',nargs='+',type=int,default=[183947])
    p.add_argument('--cells',nargs='+',default=['2,1','2,2','4,1','4,4','8,1','8,8','1,1'])
    p.add_argument('--regs',nargs='+',default=['locked','port-proxy']);a=p.parse_args()
    src=json.loads((HERE/'pilot-stationary-edge-settings.json').read_text())['cases']['0']
    out=HERE/(a.name+'.jsonl');done={tuple(z['id']) for z in map(json.loads,out.open())} if out.exists() else set()
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    for seed,reg,cell in product(a.seeds,a.regs,a.cells):
        if time.time()>=end:break
        L,g=map(int,cell.split(','));key=(seed,reg,L,g,a.pitch);row=dict(id=key)
        if key in done:continue
        try:
            c,geo=setup(2,L,72,g,a.pitch,reg,opts=dict(src['opts'],fit_guard=4))
            r=measure(c,geo,OPA(**src['o']),None,64,src['edge'],seed,a.calls,fit=8);row['result']=r;json.dumps(row,allow_nan=False)
        except (ArithmeticError,ValueError) as ex:row['failure']=str(ex)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
