"""Data field makes one complete native-frame trip while idler takes T+T/N.

Continuous chronology retains old-slot tail optical fields that a reset or
periodic-roll simulation would drop or attribute to the wrong pump.
"""
import argparse,json
from math import sqrt,pi
import numpy as np
from scipy.sparse.linalg import gmres,LinearOperator
from inverse_program import (relative,PORT_PHOTONS,PHOTON_PJ,COUPLING,SOA,PUMP_PHOTON_FJ,sampled_noise)
from wrapped_sfg import prepare
from grouped_circular_stress import depleted,to_time
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def drive(w,k,slope,g):
    return [p.conj() for p in prepare(w.conj(),k,slope,g,0.)]

def train(layout,x,slope,g,up,model,collect='current',segment_hops=1):
    n=x.shape[-1];ns=n*up;k=len(layout)
    combined=np.zeros((len(x),2*n-1),complex)
    d0=to_time(x,ns)*sqrt(PORT_PHOTONS/k)
    phase=np.exp(-2j*pi*np.arange(2*n-1)/n)
    offset=0;energy=0.
    for seq in layout:
        dat=d0.copy();last=np.zeros_like(dat);early=np.zeros_like(dat[:,-up:])
        for j,tones in enumerate(seq):
            p=to_time(tones,ns);energy+=sum(abs(tones)**2)*PUMP_PHOTON_FJ/1000
            idl=np.concatenate((early,last[:,:-up]),axis=1)*10**(-.5*segment_hops/20)
            if model=='depleted':
                dat,idl=depleted(dat,p,idl,slope,12)
            elif model=='rotation':
                a=COUPLING*sqrt(slope)*abs(p);v=COUPLING*sqrt(slope)*p*np.sinc(a/pi)
                dat,idl=dat*np.cos(a)-v.conj()*idl,dat*v+idl*np.cos(a)
            else:
                idl+=COUPLING*sqrt(slope)*dat*p
            early=last[:,-up:];last=idl
            if j+1<len(seq):dat*=10**(-.4*segment_hops/20)
        offset+=len(seq)
        # A common native output clock reads the current full T interval.
        raw=np.fft.fft(idl,axis=1)[:,:2*n-1]/ns
        combined+=raw*phase[None,:]**(1-offset)/sqrt(k)
    y=combined[:,:n].copy();y[:,:-1]+=combined[:,n:]
    return y*sqrt(g/(2*PORT_PHOTONS)),energy

def solve(w,k,slope,g,up,iters,inner):
    n=len(w);eye=np.eye(n)
    def weak(c):
        return train(drive(c.reshape(n,n),k,slope,g),eye,slope,g,up,'weak')[0].T.ravel()
    lin=LinearOperator((n*n,n*n),matvec=weak,dtype=np.complex128)
    def corr(c):
        if not inner:return c
        z,_=gmres(lin,c.ravel(),restart=inner,maxiter=1,rtol=1e-5);return z.reshape(n,n)
    b=corr(w);best=np.inf;hist=[]
    for i in range(iters+1):
        p=drive(b,k,slope,g);a=train(p,eye,slope,g,up,'rotation')[0].T
        e=relative(a,w);hist.append(e)
        if e<best:best=e;win=p
        if e<1e-6 or e>2*best:break
        b=b+.85*corr(w-a)
    return win,hist

def example(n,k,db,seed,up=8,columns=12,iters=8,inner=4,profile='dense'):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]))
    ds=rng.normal(size=(2,n,n));ds/=np.linalg.norm(ds,axis=2,keepdims=True)
    if profile=='correlated':
        ds=ds*.3+ds[:,:1,:]*.7;ds/=np.linalg.norm(ds,axis=2,keepdims=True)
    if profile=='complex':
        ds=ds+1j*rng.normal(size=(2,n,n))/sqrt(n);ds/=np.linalg.norm(ds,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(columns,n));slope=4.;g=10**(db/10)
    a=x@ds[0].T;b=a@ds[1].T
    p,h=solve(ds[0],k,slope,g,up,iters,inner);q,h2=solve(ds[1],k,slope,g,up,iters,inner)
    y,opt=train(p,x,slope,g,up,'depleted');z=train(q,y,slope,g,up,'depleted')[0]
    nr=np.random.default_rng(np.random.SeedSequence([n,seed,731]))
    zn=train(q,y+sampled_noise(nr,y.shape,g),slope,g,up,'depleted')[0]+sampled_noise(nr,y.shape,g)
    amp=n*PORT_PHOTONS*PHOTON_PJ*(1-1/g)/SOA
    v=evaluate((MVMCall(i,n*n,amp,(PumpRead('W',0,opt,.99),)) for i in range(17)),{'W':ReturnPath(.8)})
    return dict(width=n,branches=k,db=db,seed=seed,profile=profile,columns=columns,basis=[min(h),min(h2)],
                single_deterministic=relative(y,a),pair_deterministic=relative(z,b),pair_noisy=relative(zn,b),
                single_expected=np.sqrt((np.sum(abs(y-a)**2)+(g-1)/PORT_PHOTONS*y.size)/np.sum(abs(a)**2)),
                fresh_fj=v['fresh_wall_fj_per_mac'],same17_fj=v['wall_fj_per_mac'],amplifier_wall_pj=amp,
                delivered_pump_pj=opt,data_trip_ps=40,idler_trip_ps=40+40/n,two_short_rings_per_bank=k*2,
                total_visits=n,pump_teeth=n,useful_macs_per_transit=n,outer=iters,inner=inner,up=up)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--widths',nargs='+',type=int,default=[16,24,48,64])
    a.add_argument('--branches',nargs='+',type=int,default=[2,4]);a.add_argument('--gains',nargs='+',type=float,default=[20,22,24])
    a.add_argument('--seed',type=int,default=261126);a.add_argument('--up',type=int,default=8)
    a.add_argument('--iters',type=int,default=8);a.add_argument('--inner',type=int,default=4)
    z=a.parse_args()
    for n in z.widths:
        for k in z.branches:
            for g in z.gains:
                print(json.dumps(example(n,k,g,z.seed,up=z.up,iters=z.iters,inner=z.inner),allow_nan=False),flush=True)
