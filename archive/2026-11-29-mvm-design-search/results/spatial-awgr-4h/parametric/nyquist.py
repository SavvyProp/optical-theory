"""Hold useful width fixed and explore root-Nyquist native pulses with paid extra physical comb teeth."""
from dataclasses import replace
from itertools import product
from datetime import datetime,timezone
import argparse
import json
import time
from native_pulses import HERE,OPA,setup,characterize,measure

def main():
    p=argparse.ArgumentParser();p.add_argument('--name',default='nyquist');p.add_argument('--width',nargs='+',type=int,default=[72,80,88,68])
    p.add_argument('--guards',nargs='+',type=int,default=[2,4]);p.add_argument('--modes',nargs='+',default=['random','worst-signed'])
    p.add_argument('--seeds',nargs='+',type=int,default=[571931]);p.add_argument('--calls',type=int,default=16);p.add_argument('--L',default=2,type=int)
    a=p.parse_args();q=json.loads((HERE/'direct-stationary-edge-settings.json').read_text())['cases']['3']
    out=HERE/(a.name+'.jsonl');done={tuple(x['id']) for x in map(json.loads,out.open())} if out.exists() else set()
    deadline=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    for seed,F,guard,mode in product(a.seeds,a.width,a.guards,a.modes):
        if time.time()>deadline:break
        key=(seed,F,guard,mode,a.L);row=dict(id=key)
        if key in done:continue
        try:
            rot=f'raised-cosine-{guard}';d=64;g=1
            ch=characterize(F,d,25.,q['edge'],rot);row['characterization']=ch
            c,geo=setup(2,a.L,F,g,25.,'locked',opts=dict(q['opts'],native_rotation=rot))
            if mode=='worst-signed':c['focus_fraction']=ch['worst_time_fraction']
            r=measure(c,geo,OPA(**q['o']),None,d,q['edge'],seed,a.calls,fit=0,probe='legal-focus' if mode=='worst-signed' else 'random',fresh=mode=='fresh')
            row['result']=r;json.dumps(row,allow_nan=False)
        except (ValueError,ArithmeticError) as ex:row['failure']=str(ex)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
