"""Exact SVD correction for small ill-conditioned detuned-ring operators."""
import json
from math import sqrt
import numpy as np
from detuned_loops import train,drive
from grouped_circular_stress import to_time
from inverse_program import COUPLING,relative,PORT_PHOTONS,PHOTON_PJ,SOA,sampled_noise
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def operators(n,k,up):
    j=np.zeros((n*n,n*n),complex);eye=np.eye(n)
    for t in range(n*n):
        w=np.zeros((n,n));w.ravel()[t]=1
        j[:,t]=train(drive(w,k,4.,100),eye,4.,100,up,'weak')[0].T.ravel()
    return np.linalg.svd(j,full_matrices=False)

def test(n,k,db,seed,op,cutoff,regularizer,up=8):
    u,e,v=op;g=10**(db/10);a=e/(e**2+regularizer**2);a[e<cutoff]=0
    inv=(v.conj().T*a)@u.conj().T
    def solve(w):
        c=(inv@w.ravel()).reshape(n,n);eye=np.eye(n);best=np.inf;hist=[]
        for j in range(15):
            p=drive(c,k,4.,g);t=train(p,eye,4.,g,up,'rotation')[0].T
            err=relative(t,w);hist.append(err)
            if err<best:best=err;win=p
            if err>best*1.5 or err<1e-6:break
            c+=.6*(inv@(w-t).ravel()).reshape(n,n)
        return win,min(hist)
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ds=rng.normal(size=(2,n,n));ds/=np.linalg.norm(ds,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(24,n));ta=x@ds[0].T;tb=ta@ds[1].T
    p,e1=solve(ds[0]);q,e2=solve(ds[1])
    peak=max(COUPLING*2*np.max(abs(to_time(t,n*up))) for layout in (p,q) for prog in layout for t in prog)
    if peak>10:
        return dict(width=n,branches=k,db=db,seed=seed,cutoff=cutoff,reg=regularizer,basis=[e1,e2],
                    peak_rotation=peak,status='strong inverse requires >10-radian peak rotation; excluded from finite pump replay')
    y,opt=train(p,x,4.,g,up,'depleted');z=train(q,y,4.,g,up,'depleted')[0];nr=np.random.default_rng(seed+731)
    zn=train(q,y+sampled_noise(nr,y.shape,g),4.,g,up,'depleted')[0]+sampled_noise(nr,y.shape,g)
    amp=n*PORT_PHOTONS*PHOTON_PJ*(1-1/g)/SOA
    quote=evaluate((MVMCall(i,n*n,amp,(PumpRead('W',0,opt,.99),)) for i in range(17)),{'W':ReturnPath(.8)})
    return dict(width=n,branches=k,db=db,seed=seed,cutoff=cutoff,reg=regularizer,basis=[e1,e2],pair_det=relative(z,tb),
                pair_noisy=relative(zn,tb),fresh_fj=quote['fresh_wall_fj_per_mac'],same17_fj=quote['wall_fj_per_mac'])
if __name__=='__main__':
    for n in [16,24,32]:
        for k in [2,4]:
            op=operators(n,k,8)
            for db in [20,24]:
                for cutoff,reg in [(1e-8,0),(.05,.05),(.1,.1),(.2,.2)]:
                    print(json.dumps(test(n,k,db,261126,op,cutoff,reg),allow_nan=False),flush=True)
