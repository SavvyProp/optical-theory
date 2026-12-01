"""Loaded per-output-tooth gain, in addition to one projection per vector."""
import json
import numpy as np
from pathlib import Path
from crt import CRT
from packet import make_matrix
HERE=Path(__file__).resolve().parent

def panel(c,seed):
    rng=np.random.default_rng(seed);m=CRT(dict(c,device=seed));w=make_matrix(rng,64,'dense');m.program(w)
    _,m.mean,_=m.flow(m.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(6,64))),rng,training=True,dynamic=False)
    stor=None;state=np.full(2,np.log(10)*(c['gain_db']+c['trim_db'])/10);numer=np.zeros(64,complex);den=np.zeros(64);noisy=0.;full=0.
    for j in range(96):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(2,64));t=x@w.T
        y,stor,_=m.flow(m.encode(x),rng,return_data=stor)
        field,state,_,_=m.amplify(y,state,rng,True);yc=np.fft.fft(m.clean[:,m.sl],axis=-1)[:,m.grid]/m.fs
        numer+=(yc*t).sum(axis=0);den+=(t*t).sum(axis=0)
        a,b,_=m.scores(field,m.encode(t));noisy+=a;full+=b
    scale=numer/den;db=20*np.log10(abs(scale))
    return dict(seed=seed,full_rms=float(np.sqrt(noisy/full)),min_row_gain_db=float(db.min()),max_row_gain_db=float(db.max()),min_row=int(db.argmin()),max_phase_degrees=float(np.max(abs(np.angle(scale,deg=True)))),per_tooth_gain_db=db.tolist())
if __name__=='__main__':
    cs=json.loads((HERE/'calibrated-star.json').read_text())
    with (HERE/'gain-map.jsonl').open('w',buffering=1) as f:
        for seed in (12377,56713,93077):
            for key in ('full 8-way input, design target','full 8-way input, intermediate losses'):
                c=cs[key];out=panel(c,seed);f.write(json.dumps(dict(panel=key,**out))+'\n')
