"""Search a single-core modal Hankel bank at fixed tooth count."""
from datetime import datetime,timezone
import json
import random
import time
import numpy as np
from coupling import HERE,chart,geometry

def main():
    deadline=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    state=HERE/'status.json';old=json.loads(state.read_text()) if state.exists() else {}
    i=old.get('trials',0);valid=old.get('feasible',0);best=old.get('best',{})
    with (HERE/'improvements.jsonl').open('a',buffering=1) as fp:
        while time.time()<deadline:
            rng=random.Random(62351+i);k=rng.choice([8,16,32,48,64])
            pitch=rng.choice([12.5,25.,25.,40.]);e=rng.choice([1,2]);loss=rng.choice([.1,.3,.8])
            key=f'{k}-{pitch}-{e}-{loss}'
            width=rng.uniform(1.9,6.5);height=rng.uniform(.35,.82);etch=height*rng.uniform(.35,1.)
            L=rng.choice([1.,1.5,2.,3.,4.,5.,7.]);seed=rng.randint(0,65535);ic=rng.choice([0,1,2])
            if key in best and rng.random()<.75:
                b=best[key];width,height,etch=b['geometry_um']
                if rng.random()<.5:
                    width+=rng.uniform(-.21,.21);height+=rng.uniform(-.04,.04);etch=min(height,max(.08,etch+rng.uniform(-.04,.04)))
                if rng.random()<.6:L=max(.6,min(9.,b['length_mm']*rng.uniform(.8,1.2)))
                if rng.random()<.45:seed=b['phase_seed']
                if rng.random()<.7:ic=b['pattern']
            g=geometry(round(width,3),round(height,3),round(etch,3))
            if g is not None:
                row=chart(g,L,pitch,k,e,seed,ic,loss)
                if row is not None:
                    valid+=1;score=row['loss_adjusted_slope_per_pj']/(1+max(0.,np.log10(max(1.,row['worst_condition']/80.))))
                    if key not in best or score>best[key]['score']:
                        row=chart(g,L,pitch,k,e,seed,ic,loss,probed=True)
                        row.update(trial=i,score=score,phase_seed=seed,pattern=ic,key=key)
                        best[key]=row;fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            i+=1
            if i%50==0 or time.time()>=deadline:
                tmp=state.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=i,feasible=valid,updated_utc=datetime.now(timezone.utc).isoformat(),complete=time.time()>=deadline,best=best)));tmp.replace(state)
if __name__=='__main__':main()
