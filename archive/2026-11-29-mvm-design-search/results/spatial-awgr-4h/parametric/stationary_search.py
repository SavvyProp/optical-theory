"""Search stationary spatial cross-block banks with the physical pumped egress in the loop."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import math
import random
import time
import warnings
import numpy as np
from stationary_opa import HERE,OPA,Chain,setup,physical

def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    f=HERE/'stationary-status.json';state=json.loads(f.read_text()) if f.exists() else {}
    i=state.get('trials',0);pools=state.get('elite',{});bad=state.get('failures',0)
    with (HERE/'stationary-trials.jsonl').open('a',buffering=1) as fp:
        while time.time()<end:
            rng=random.Random(5092793+i);n=(128,64,128,256,128,256)[i%6];reg=('locked','port-proxy')[(i//6)%2]
            mode=('real-quadrature','phase-preserving')[(i//12)%2]
            bright=('variable','180k')[(i//24)%2];key=f'{n}-{reg}-{mode}-{bright}'
            pool=pools.get(key,[]);hold=bool(pool) and i//48%5==4
            base=None
            if pool and (hold or rng.random()<.82):
                base=pool[0] if hold else rng.choice(pool[:3])
                geo_set=base['site'];h,L,F,g,pitch=geo_set;o=OPA(**base['o']);opts=base['opts'].copy()
                ch=Chain(**base['chain']) if base.get('chain') else None
            else:
                h=2 if n==128 and rng.random()<.8 else rng.choice([1,2,4]);F=n//h
                L=rng.choice([1,2,2,4,4,8]);g=rng.choice([k for k in [1,2,4,8] if L%k==0]);pitch=25. if F<=128 else 12.5
                start=json.loads((HERE/'refined-status.json').read_text())['elite']
                seed_group=f'{128 if n==64 else n}-{mode}-'+('variable' if bright=='variable' else 'standard')
                ref=start[seed_group][0];o=OPA(**ref['o']);opts=dict(bright=float(ref['c']['bright']),gain_db=float(ref['c']['gain_db']),
                     trim_db=.38,restorer_read_margin_ps=1.8,output_shutter_ps=1.5,fit_steps=4,chirp=0.,cap_db=30.)
                ch=Chain(group=2,length_ratio=1.1) if h>1 and rng.random()<.24 else None
            if not hold:
                level=base['p05'] if base else 0.
                if rng.random()<.2:
                    L=rng.choice([1,2,4,8]);g=rng.choice([v for v in [1,2,4,8] if L%v==0])
                opts.update(bright=180000 if bright=='180k' else np.clip(opts['bright']*math.exp(rng.gauss(0,.18)),30000,150000),
                      gain_db=np.clip(opts['gain_db']+rng.gauss(0,.5),21.,29.5),trim_db=np.clip(opts['trim_db']+rng.gauss(0,.08),.05,1.),
                      restorer_read_margin_ps=np.clip(opts['restorer_read_margin_ps']+rng.gauss(0,.35),.3,4.))
                o=replace(o,scheme=mode,pump_excess_db=np.clip(o.pump_excess_db+np.clip(-.20*level,-.4,.4)+rng.gauss(0,.07),-.8,1.3),
                              length_mm=np.clip(o.length_mm+rng.gauss(0,1.),8.,22.),coupling=np.clip(o.coupling+rng.gauss(0,.05),.4,.9),
                              prefilter_kind='none' if mode=='real-quadrature' else 'native',slices=4,steps_per_slice=4,
                              reference_phase_rad=.035,return_gdd_ps2=.025)
            calls=96 if hold else 7;t=time.time();seed=3018727+197*i
            row=dict(i=i,phase='holdout' if hold else 'fit',group=key,seed=seed)
            try:
                c,geom=setup(h,L,F,g,pitch,reg,opts=opts);c['device_seed']=102531+seed%2813
                with warnings.catch_warnings(),np.errstate(invalid='raise',over='raise'):
                    warnings.simplefilter('ignore',RuntimeWarning);r=physical(c,geom,o,ch,seed,calls)
                json.dumps(r,allow_nan=False);a,b=r['layers'];area=r['restoration_layout']['occupied_optical_mm2']
                score=max(z['including_1V_gates_fj'] for z in [a,b])+175*max(0,a['full_rms']-.1)+120*max(0,b['full_rms']-.15)+5*max(0,-.1-min(z['min_local_gain_db'] for z in [a,b]))+.04*max(0,area-50)+.09*max(0,area-100)
                row.update(r,score=score)
                if not hold:
                    pool=pools.setdefault(key,[]);pool.append(dict(i=i,score=score,site=[h,L,F,g,pitch],opts=opts,
                         o=asdict(o),chain=asdict(ch) if ch else None,p05=np.mean([z['p05_local_gain_db'] for z in [a,b]])-.04))
                    pool.sort(key=lambda a:a['score']);del pool[6:]
            except (ArithmeticError,ValueError,KeyError) as e:bad+=1;row.update(failed=str(e),geometry=[h,L,F,g,pitch],opts=opts)
            row.update(seconds=time.time()-t,utc=datetime.now(timezone.utc).isoformat());fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n');i+=1
            tmp=f.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=i,failures=bad,elite=pools,utc=row['utc'],complete=time.time()>=end)));tmp.replace(f)
if __name__=='__main__':main()
