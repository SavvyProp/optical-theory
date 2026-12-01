"""Refine the promising high-width multi-rail MVM without changing the precision or area objective."""
from datetime import datetime,timezone
from dataclasses import replace
from itertools import product
import argparse,json,random,time
import numpy as np
from spatial_widths import HERE,test

def main():
    p=argparse.ArgumentParser();p.add_argument('--dim',type=int,default=96);p.add_argument('--name',default='size-refine');p.add_argument('--hold',action='store_true')
    p.add_argument('--quick-fresh',action='store_true',help='Replay four new independently changed matrices on the already frozen setting.')
    a=p.parse_args();base=json.loads((HERE/f'spatial-3x{a.dim}-fixed.json').read_text())['setting']
    if a.quick_fresh and not a.hold:p.error('--quick-fresh requires --hold')
    stem=a.name+f'-{a.dim}';train=HERE/(stem+'.jsonl');out=HERE/(stem+'-heldout.jsonl') if a.hold else train
    if a.quick_fresh:out=HERE/(stem+'-quick-fresh.jsonl')
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    pool=[x for x in map(json.loads,train.open()) if 'score'in x] if train.exists() else []
    done={x['i'] for x in map(json.loads,out.open())} if out.exists() else set()
    if a.hold:
        f=HERE/(stem+'-fixed.json')
        if not f.exists():f.write_text(json.dumps(min(pool,key=lambda x:x['score'])['setting'],indent=1)+'\n')
        fixed=json.loads(f.read_text())
    for i in ([101] if a.quick_fresh else range(4 if a.hold else 120)):
        if i in done:continue
        if time.time()>=end:break
        rng=random.Random(2073823+117*i+a.dim)
        if a.hold:s=fixed
        else:
            pick=(base if i<6 or not pool or rng.random()<.22 else rng.choice(sorted(pool,key=lambda x:x['score'])[:3])['setting'])
            s=json.loads(json.dumps(pick));H,L,F,g,pitch=s['site'];o=s['opa'] if 'opa'in s else s['o']
            opt=s['opts'];opt['bright']=np.clip(opt['bright']*np.exp(rng.gauss(.09,.24)),38000,145000)
            opt['gain_db']=np.clip(opt['gain_db']+rng.gauss(-.15,.55),25.5,30.)
            opt['trim_db']=np.clip(opt['trim_db']+rng.gauss(-.04,.09),.05,.64)
            o['pump_excess_db']=np.clip(o['pump_excess_db']+rng.gauss(-.04,.13),-.35,.7)
            o['length_mm']=np.clip(o['length_mm']+rng.gauss(.0,1.0),9.,21.)
            s['edge']=np.clip(s['edge']+rng.gauss(.02,.28),.8,3.)
            if i%4==0:s['site'][2]=a.dim+rng.choice([4,8,12,16])
            if i%6==1:opt['native_rotation']='raised-cosine-4'
            if i%6==2:opt['native_rotation']='guard-cardinal'
            if i%8==3:opt.update(code_fit_steps=1,code_fit_inputs=48,code_fit_target_db=.16)
            else:opt.pop('code_fit_steps',None)
            s['fit']=8 if i%5 else 0
        seed=(942569 if a.hold else 107243)+389*i
        x=dict(i=i,seed=seed,setting=s)
        try:
            calls=4 if a.quick_fresh else ((96 if i%2==0 else 12) if a.hold else 8)
            r,score=test(s,seed,calls,a.hold and i%2==1)
            v=r['layers'];e=max(z['with_1V_gates_fj'] for z in v);gain=min(z['min_local_gain_db'] for z in v)
            # Leave headroom for device/weight variation in long independent tests.
            score=e+260*max(0,v[0]['whole_record_rms']-.093)+190*max(0,v[1]['whole_record_rms']-.137)+8*max(0,.02-gain)
            x.update(result=r,score=score);json.dumps(x,allow_nan=False)
            if not a.hold:pool.append(x)
        except (ValueError,ArithmeticError) as exc:x['failure']=str(exc)
        x['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as f:f.write(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
