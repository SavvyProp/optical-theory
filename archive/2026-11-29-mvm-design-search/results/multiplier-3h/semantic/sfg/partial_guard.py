"""One input guard tap per packet or no guard; free-running delay per idler pass."""
import argparse
import json
from math import sqrt,pi
import numpy as np
from scipy.sparse.linalg import gmres, LinearOperator
from inverse_program import (relative,PORT_PHOTONS,PHOTON_PJ,COUPLING,SOA,PUMP_PHOTON_FJ,
                             sampled_noise)
from wrapped_sfg import prepare
from grouped_circular_stress import depleted,to_time
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def guarded(samples,n,up,h):
    # A single programmable input tap splits the leading h slices and sends
    # them one period later on a delay. Reinsert the delayed tap after the main.
    if not h:return samples
    hq=h*up
    return np.concatenate((samples[...,:hq]/sqrt(2),samples[...,hq:],samples[...,:hq]/sqrt(2)),axis=-1)

def train(layout,x,slope,g,up,h,model):
    n=x.shape[-1];ns=n*up;k=len(layout)
    combo=np.zeros((len(x),2*n-1),complex)
    d0=guarded(to_time(x,ns),n,up,h)*sqrt(PORT_PHOTONS/k)
    ph=np.exp(2j*pi*np.arange(2*n-1)/n)
    offset=0;energy=0.
    for seq in layout:
        idl=np.zeros_like(d0);dat=d0.copy();lf=len(seq)
        for j,tones in enumerate(seq):
            raw=to_time(tones,ns)
            p=np.concatenate((raw,raw[:h*up]))
            energy+=np.sum(abs(p)**2)/ns*PUMP_PHOTON_FJ/1000
            if model=='depleted':
                dat,idl=depleted(dat,p,idl,slope,12)
            elif model=='rotation':
                a=COUPLING*sqrt(slope)*abs(p);v=COUPLING*sqrt(slope)*p*np.sinc(a/pi)
                dat,idl=dat*np.cos(a)-v.conj()*idl,dat*v+idl*np.cos(a)
            else:
                idl+=COUPLING*sqrt(slope)*dat*p
            if j+1<lf:
                dat*=10**(-.4/20)
                idl=np.pad(idl[:,up:],((0,0),(0,up)))*10**(-.5/20)
        offset+=lf
        # Static relative phases are applied when the known raw teeth have
        # been projected out of the common first native period in every bank.
        raw=np.fft.fft(idl[:,:ns],axis=1)[:,:2*n-1]/ns
        combo+=raw*ph[None,:]**(1-offset)/sqrt(k)
    y=combo[:,:n].copy();y[:,:-1]+=combo[:,n:]
    return y*sqrt(g/(2*PORT_PHOTONS)),energy

def solve(w,k,slope,g,up,h,steps,inner):
    n=len(w);eye=np.eye(n)
    def weak(c):
        p=prepare(c.reshape(n,n),k,slope,g,0.)
        return train(p,eye,slope,g,up,h,'weak')[0].T.reshape(-1)
    l=LinearOperator((n*n,n*n),matvec=weak,dtype=np.complex128)
    def correction(residual):
        if inner==0:return residual
        a,_=gmres(l,residual.reshape(-1),restart=inner,maxiter=1,rtol=1e-5)
        return a.reshape(n,n)
    c=correction(w);best=np.inf;hist=[]
    for i in range(steps+1):
        p=prepare(c,k,slope,g,0.)
        actual=train(p,eye,slope,g,up,h,'rotation')[0].T
        e=relative(actual,w);hist.append(e)
        if e<best:best=e;winner=p
        if e<1e-6 or e>2*best:break
        c=c+.83*correction(w-actual)
    return winner,hist

def example(n,k,db,seed,guard,up=8,columns=12,iters=9,inner=3,profile='dense',amp=1.):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]))
    mats=rng.normal(size=(2,n,n));mats/=np.linalg.norm(mats,axis=2,keepdims=True)
    if profile=='correlated':
        mats=mats*.3+mats[:,:1,:]*.7;mats/=np.linalg.norm(mats,axis=2,keepdims=True)
    if profile=='sparse':
        mats[mats**2<np.median(mats**2,axis=2,keepdims=True)]=0
        mats/=np.linalg.norm(mats,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(columns,n))*amp
    slope=4.;g=10**(db/10);h=min(n,round(guard*(int(np.ceil(n/k))-1)))
    target=x@mats[0].T;target2=target@mats[1].T
    p,h1=solve(mats[0],k,slope,g,up,h,iters,inner)
    q,h2=solve(mats[1],k,slope,g,up,h,iters,inner)
    y,opt=train(p,x,slope,g,up,h,'depleted');z,_=train(q,y,slope,g,up,h,'depleted')
    nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]))
    yn=y+sampled_noise(nr,y.shape,g)
    zn=train(q,yn,slope,g,up,h,'depleted')[0]+sampled_noise(nr,y.shape,g)
    ampwall=n*PORT_PHOTONS*PHOTON_PJ*(1-1/g)/SOA
    price=evaluate((MVMCall(i,n*n,ampwall,(PumpRead('W',0,opt,.99),)) for i in range(17)),{'W':ReturnPath(.8)})
    return dict(width=n,branches=k,db=db,seed=seed,profile=profile,input_amplitude=amp,columns=columns,
                guard_ratio=guard,guard_slices=h,window_ps=40*(1+h/n),gate_open_ps=40*h/n,
                basis=[min(h1),min(h2)],pair_deterministic=relative(z,target2),single_deterministic=relative(y,target),
                single_expected=np.sqrt((np.sum(abs(y-target)**2)+(g-1)/PORT_PHOTONS*y.size)/np.sum(abs(target)**2)),
                pair_noisy=relative(zn,target2),fresh_fj=price['fresh_wall_fj_per_mac'],
                same17_fj=price['wall_fj_per_mac'],delivered_pump_pj=opt,ampwall_pj=ampwall,
                compute_guides=k,compute_visits=n,pump_teeth=n,useful_macs_per_transit=n,input_tap_switches=2*int(h>0),
                additional_final_branch_phase_registers=k,weak_krylov_iters=inner,outer_iters=iters,oversample=up)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--widths',nargs='+',type=int,default=[16,24,48])
    a.add_argument('--gains',type=float,nargs='+',default=[20,22,24]);a.add_argument('--branches',type=int,nargs='+',default=[2,4])
    a.add_argument('--guards',nargs='+',type=float,default=[0,.5,1.]);a.add_argument('--seed',type=int,default=261126)
    a.add_argument('--up',type=int,default=8);a.add_argument('--iters',type=int,default=7);a.add_argument('--inner',type=int,default=3)
    args=a.parse_args()
    for n in args.widths:
        for k in args.branches:
            for g in args.gains:
                for h in args.guards:
                    print(json.dumps(example(n,k,g,args.seed,h,args.up,iters=args.iters,inner=args.inner),allow_nan=False),flush=True)
