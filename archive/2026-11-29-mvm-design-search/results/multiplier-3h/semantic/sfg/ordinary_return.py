"""Seventeen-column waveform retention for the ordinary-diagonal native design."""
import json
from math import sqrt
import numpy as np
from packed_reservoir import Bank
from ordinary_diagonals import layout,flow
from nonlinear_compiler import iterate
from serial_terminal import design
from inverse_program import PORT_PHOTONS,PHOTON_PJ,SOA,relative,sampled_noise
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def test(n,k,l,db,bright,seed,tau,coupler,return_db=.8,streams=5,calls=17):
    g0=10**(db/10);u,c=design(l,.65,3,.25,.08,.25,.3,groups=l);a=c.sum()/sqrt(l);rw=c*sqrt(l)/a
    g=g0*a*a;fixed=sum(u*u)/.032;up=max(24,6*l+4);slope=4.
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    xs=rng.uniform(-sqrt(3),sqrt(3),(calls,streams,n));nr=np.random.default_rng(seed+733)
    def fit(w):
        mk=lambda z:layout(z,k,l,g,slope)
        z,h,_=iterate(w.astype(complex),w,lambda q:flow(mk(q),np.eye(n),g,slope,rw,bright,'rotation')[0].T,15,4)
        return mk(z)
    ps=list(map(fit,ws));banks=[Bank(n,l,up,return_db,coupler,tau,0.,0.,np.random.default_rng(seed+j)) for j in [0,1]]
    for bb in banks:bb.indices=np.concatenate([np.arange(2*n-1)+3*j*n for j in range(l)])
    total=0.;fresh=0.;err=0.;norm=0.;parts=[];per=[]
    for col in xs:
        y=col
        for stage in [0,1]:
            b=banks[stage];b.reset()
            y,_,_=flow(ps[stage],y,g,slope,rw,bright,'depleted',up=up,device=b)
            y+=sampled_noise(nr,y.shape,g0)*sqrt(PORT_PHOTONS/bright)
            if stage==0:
                nom,added,cold,mode,dist,_,_=b.total;total+=added;fresh=nom
                parts.append(dict(mode=mode/nom,incoming_diff=sqrt(dist/nom),refill_fraction=added/nom))
        target=col@ws[0].T@ws[1].T
        err+=np.sum(abs(y-target)**2);norm+=np.sum(abs(target)**2);per.append(relative(y,target))
    ampwall=n*bright*PHOTON_PJ*(1-1/g0)/SOA
    read=evaluate((MVMCall(i,n*n,ampwall,(PumpRead('end',0,fixed,1.),)) for i in range(calls)),{'end':ReturnPath(1.4)})
    return dict(width=n,branches=k,lanes=l,gamp_db=db,brightness=bright,seed=seed,return_db=return_db,
                delay_error_ps=tau,field_coupling=coupler,actual_17_weight_injection_wall_pj=total/.25,
                fresh_W_shared_terminal_fj=read['wall_fj_per_mac']+fresh/.25*1000/n**2,
                same17_fj=read['wall_fj_per_mac']+(total/calls)/.25*1000/n**2,
                energy_weighted_noisy_pair=sqrt(err/norm),call_pair=per,first_matrix_returns=parts)
if __name__=='__main__':
    for n,g in [(48,25),(64,24)]:
        for seed in [101,117,261126]:
            for coupler,delay in [('matched',0.),('.8',0.),('matched',.003),('.65',.003)]:
                print(json.dumps(test(n,2,2,g,100000,seed,delay,coupler),allow_nan=False),flush=True)
