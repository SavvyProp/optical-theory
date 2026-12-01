"""Explore steady erbium gain at fixed supplied pump with a stationary dense-MVM circuit."""
from dataclasses import replace,asdict
from datetime import datetime,timezone
import json
import random
import time
import warnings
import numpy as np
from edf import HERE,Er,setup,run

def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    f=HERE/'status.json';state=json.loads(f.read_text()) if f.exists() else {}
    i=state.get('trials',0);bad=state.get('failures',0);pools=state.get('elite',{})
    with (HERE/'trials.jsonl').open('a',buffering=1) as fp:
        while time.time()<end:
            seed=8916317+i*137;rng=random.Random(seed)
            n=[128,64,128,192,256,128,256,128][i%8]
            regime=['fiber-11mW','fiber-tunable','integrated-reference','fiber-package-stress'][(i//8)%4]
            brightness=['matched','variable'][(i//32)%2];key=f'{n}-{regime}-{brightness}'
            pool=pools.get(key,[]);hold=bool(pool) and (i//64)%4==3
            if pool and (hold or rng.random()<.76):
                pick=pool[0] if hold else rng.choice(pool[:3])
                h,L,F,g,pitch=pick['site'];q=Er(**pick['q']);opt=pick['opts'].copy()
            else:
                h=rng.choice([2,2,4]);L=rng.choice([1,2,4,8]);F=n//h;g=rng.choice([k for k in [1,2,4,8] if L%k==0])
                pitch=25. if F<=128 else 12.5;opt=dict(bright=180000,fit_steps=4,chirp=0.,output_shutter_ps=1.5,
                                 erbium_shutter_margin_ps=1.25,slices=3,sat_pj=100.,fit_guard=0)
                q=Er(grouped=rng.choice([1,2]),target_bias_db=rng.uniform(-.1,.5))
                if regime=='integrated-reference':
                    q=replace(q,platform='integrated',pump_optical_mw=73.6,grouped=1,facet_each_db=.2,span_gain_droop_db=2.,nf_db=4.8,
                              fiber_m=.10,beta2_ps2_m=.10,fiber_nonlinearity_per_W_km=90.)
                elif regime=='fiber-package-stress':
                    q=replace(q,laser_to_pump=.25,facet_each_db=1.5,nf_db=6.3,fiber_m=35.,span_gain_droop_db=3.,
                              residual_delay_fs=85.,residual_rotation_rad=.035)
            if not hold:
                q=replace(q,target_bias_db=float(np.clip(q.target_bias_db+rng.gauss(0,.12),-.4,.8)))
                if regime in ('fiber-tunable','fiber-package-stress'):q=replace(q,pump_optical_mw=rng.choice([11.,14.,18.,24.,36.,54.]))
                if rng.random()<.25:
                    L=rng.choice([1,2,4,8]);g=rng.choice([k for k in [1,2,4,8] if L%k==0])
                opt['bright']=180000 if brightness=='matched' else rng.choice([45000,75000,100000,130000,160000])
                opt['erbium_shutter_margin_ps']=rng.choice([.75,1.25,1.5,2.5])
            t=time.time();calls=96 if hold else 7;row=dict(i=i,key=key,phase='holdout' if hold else 'fit',seed=seed)
            try:
                c,geo=setup(h,L,F,g,pitch,'port-proxy' if regime=='fiber-package-stress' else 'locked',opts=opt);c['device_seed']=120911+seed%12817
                with warnings.catch_warnings(),np.errstate(invalid='raise',over='raise'):
                    warnings.simplefilter('ignore',RuntimeWarning);r=run(c,geo,q,seed,calls)
                json.dumps(r,allow_nan=False);a,b=r['layers'];area=r['total_occupied_pic_mm2']
                score=max(a['including_1V_gates_fj'],b['including_1V_gates_fj'])+180*max(0,a['full_rms']-.1)+120*max(0,b['full_rms']-.15)+5*max(0,-.1-min(z['min_local_gain_db'] for z in [a,b]))+.05*max(0,area-50)+.09*max(0,area-100)
                row.update(r,score=score)
                if not hold:
                    pool=pools.setdefault(key,[]);pool.append(dict(i=i,score=score,site=[h,L,F,g,pitch],q=asdict(q),opts=opt))
                    pool.sort(key=lambda z:z['score']);del pool[5:]
            except (ArithmeticError,ValueError,KeyError) as exc:bad+=1;row.update(failed=str(exc),site=[h,L,F,g,pitch],q=asdict(q),opts=opt)
            row.update(utc=datetime.now(timezone.utc).isoformat(),seconds=time.time()-t)
            fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');i+=1
            tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=i,failures=bad,elite=pools,utc=row['utc'],complete=time.time()>=end)));tmp.replace(f)
if __name__=='__main__':main()
