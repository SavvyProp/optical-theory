"""Two opposite single-mode squeezing pumps and real 50:50 hybrids.

Compare matched type-0 directions with a type-II native process. The two
directional arms need the same delivered pump field each. Phase drift is applied
between the two hybrid arms, after every physical pass. The simulation is
periodic, undepleted, deterministic and covers the full native basis.
"""
import json
from pathlib import Path

import numpy as np

from optimize import masks, propagate, weight


def field(program, gain_db, phase, matched_loss=.35):
    branches=4
    n=len(program)
    depth=n//branches
    grid=n*4
    gain=10**(gain_db/20)
    tr=10**(-matched_loss/20)
    pump=masks(program)*branches/(gain*tr**(depth-1))
    basis=np.exp(2j*np.pi*np.arange(n)[:,None]*np.arange(grid)/grid)/np.sqrt(branches)
    native=np.zeros_like(basis)
    for b in range(branches):
        a=np.roll(basis,-b*depth*4,axis=1)
        c=np.zeros_like(a)
        for t in range(depth):
            plus,minus=(a+c)/np.sqrt(2),(a-c)/np.sqrt(2)
            z=np.fft.ifft(pump[b*depth+t],n=grid)*grid
            ang=abs(z)
            v=np.ones_like(ang)
            np.divide(np.sinh(ang),ang,out=v,where=ang>0)
            v=z*v
            co=np.cosh(ang)
            plus=(co*plus+v*plus.conj())*np.exp(.5j*phase[b,t])
            minus=(co*minus-v*minus.conj())*np.exp(-.5j*phase[b,t])
            a,c=(plus+minus)/np.sqrt(2),(plus-minus)/np.sqrt(2)
            if t+1<depth:
                a=tr*np.roll(a,-4,axis=1)
                c*=tr
        native+=c/np.sqrt(branches)
    return (np.fft.fft(native,axis=1).T*(gain/grid))[:n]


def trial(seed,db):
    w=weight(64,seed,'dense')
    prog=w.astype(complex)
    for _ in range(4):
        ref,_=propagate(prog,4,db,.35,.35)
        prog+=w-ref[:64]
    ref,_=propagate(prog,4,db,.35,.35)
    pure=field(prog,db,np.zeros((4,16)))
    np.testing.assert_allclose(pure,ref[:64],atol=1.e-13)
    rng=np.random.default_rng(seed)
    independent=rng.normal(size=(4,16))
    rows=[]
    for position,phase in [('common',np.ones((4,16))),('per_branch',np.broadcast_to(rng.normal(size=(4,1)),(4,16))),('per_visit',independent)]:
        for mrad in (1,2,5,10):
            y=field(prog,db,mrad*1.e-3*phase)
            rows.append(dict(mode=position, phase_mrad=mrad,relative_single_stage_error=float(np.linalg.norm(w-y)/np.linalg.norm(w))))
    return dict(seed=seed,gain_db=db,hybrid_identity_error=float(abs(pure-ref[:64]).max()), drift=rows)


if __name__=='__main__':
    rec=dict(
        power_parity=[dict(extra_roundtrip_db=l,min_type0_to_typeII_slope_ratio=2*10**(15*l/10))
                 for l in (0,.05,.1,.2,.3,.5)],
        checks=[trial(seed,db) for seed in (101,36117) for db in (25.,29.)])
    Path(__file__).with_suffix('.json').write_text(json.dumps(rec,indent=2)+'\n')
