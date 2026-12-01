"""Cyclic idler wrap inside an unexpanded native packet using a switched delay."""
import argparse
import json
from math import sqrt, pi
import numpy as np
from scipy.special import erf
from inverse_program import (field, relative, PORT_PHOTONS, PHOTON_PJ, COUPLING, SOA, PUMP_PHOTON_FJ,
                             rotate, sampled_noise)
from grouped_circular_stress import depleted, to_time
from grouped_circular import best_branches
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def prepare(w,k,slope,g,loss_db):
    n=len(w);i=np.arange(n)
    d=w[(i[:,None]+i)%n,i]
    pumps=np.fft.ifft(d,axis=1).T*np.exp(2j*pi/n*np.outer(i,i))
    layout=[];ptr=0
    for nodes in np.array_split(i,k):
        l=len(nodes);m=np.arange(l)
        atten=10**((.4*m+(.5+loss_db)*(l-1-m))/20.)
        # Shared symmetric output frequency fold is retained.
        p=pumps[ptr:ptr+l]*atten[:,None]*(sqrt(2)*k/(sqrt(g*slope)*COUPLING))
        layout.append(p);ptr+=l
    return layout

def select_gate(n,up,edge_ps,jitter_ps=0.):
    if edge_ps==0 and jitter_ps==0:return np.ones(n*up)
    # Input and output switches pick the same delayed segment; their selected
    # field transmission multiplies, giving sin² or cos². Offset is the same
    # for the two controls. Gaussian-smoothed edge of angular switch command.
    t=(np.arange(n*up)+.5)*40/(n*up)
    delta=40/n
    sigma=max(edge_ps/2.563,1e-12) # 10--90% rise of Gaussian step
    sm=0.
    for k in [-1,0,1]:
        sm+=.5*(erf((t-jitter_ps-k*40)/(sqrt(2)*sigma))-erf((t-jitter_ps-k*40-delta)/(sqrt(2)*sigma)))
    angle=pi/2*sm
    return np.where(t<delta,np.sin(angle)**2,np.cos(angle)**2)

def through(layout,x,slope,g,loss_db=0.,edge=0.,up=8,steps=12,exact=False,jitter=0.,interaction=None):
    n=len(x[0]);samples=n*up;k=len(layout);dtype=complex
    combined=np.zeros((len(x),2*n-1),dtype=dtype)
    gate=select_gate(n,up,edge,jitter)
    data0=to_time(x,samples)*sqrt(PORT_PHOTONS/k)
    phi=np.exp(2j*pi*np.arange(2*n-1)/n)
    end=0
    for seq in layout:
        data=data0.copy();idler=np.zeros_like(data)
        for j,tones in enumerate(seq):
            pump=to_time(tones,samples)
            if interaction is not None:data,idler=interaction(end+j,data,pump,idler,slope,steps)
            elif exact:data,idler=depleted(data,pump,idler,slope,steps)
            else:data,idler=rotate(j,data,pump,idler,slope,steps)
            if j+1<len(seq):
                data*=10**(-.4/20);idler=np.roll(idler*gate,-up,axis=1)*10**(-(.5+loss_db)/20)
        end+=len(seq)
        raw=np.fft.fft(idler,axis=-1)[:,:2*n-1]/samples
        combined+=raw*phi[None,:]**(1-end)/sqrt(k)
    v=combined[:,:n].copy();v[:,:-1]+=combined[:,n:]
    return v*sqrt(g/(2*PORT_PHOTONS))

def solve(w,k,slope,g,iters,alpha,loss_db,edge,up):
    n=len(w); c=w.astype(complex).copy();eye=np.eye(n)
    best=np.inf;hist=[]
    for it in range(iters+1):
        p=prepare(c,k,slope,g,loss_db)
        a=through(p,eye,slope,g,loss_db,edge,up,exact=False).T
        e=relative(a,w);hist.append(e)
        if e<best:best=e;out=p
        if e<2e-7 or (it>2 and e>best*2):break
        c+=alpha*(w-a)
    return out,hist

def example(n,k,db,seed,iters=12,loss_db=.2,edge=.0,alpha=.85,columns=12,up=8,jitter=0.,full=True):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));mats=rng.normal(size=(2,n,n));mats/=np.linalg.norm(mats,axis=2,keepdims=True)
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(columns,n));target=x@mats[0].T;target2=target@mats[1].T
    slope=4.;g=10**(db/10)
    layout,history=zip(*(solve(w,k,slope,g,iters,alpha,loss_db,edge,up) for w in mats))
    p,q=layout
    y=through(p,x,slope,g,loss_db,edge,up,exact=full,jitter=jitter)
    z=through(q,y,slope,g,loss_db,edge,up,exact=full,jitter=jitter)
    nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]))
    yn=y+sampled_noise(nr,y.shape,g)
    zn=through(q,yn,slope,g,loss_db,edge,up,exact=full,jitter=jitter)+sampled_noise(nr,y.shape,g)
    # One complete period at each visit. No T-level guard creation cost.
    opt=sum(np.sum(abs(x)**2) for x in p)*PUMP_PHOTON_FJ/1000
    amp=n*PORT_PHOTONS*PHOTON_PJ*(1-1/g)/SOA
    price=evaluate((MVMCall(i,n*n,amp,(PumpRead('W',0,opt,.99),)) for i in range(17)),{'W':ReturnPath(.8)})
    return dict(width=n,branches=k,seed=seed,db=db,full_three_wave=full,columns=columns,extra_idler_hop_db=loss_db,programmed_edge_10_90_ps=edge,
                residual_edge_offset_ps=jitter,interval_ps=40/n,upsample=up,iterations=iters,strong_basis_error=[min(h) for h in history],
                single_det=relative(y,target),pair_det=relative(z,target2),
                expected_single=np.sqrt((sum(abs(y-target).ravel()**2)+(g-1)/PORT_PHOTONS*y.size)/np.sum(abs(target)**2)),
                noisy_pair=relative(zn,target2),fresh_pj_vec=opt/.25+amp,
                fresh_fj=price['fresh_wall_fj_per_mac'],same17_fj=price['wall_fj_per_mac'],
                pump_optical_pj=opt,signal_amp_wall_pj=amp,switch_commands=4*(n-k),
                n_useful_macs=n*n,n_pump_teeth=n,raw_idlers=2*n-1,compute_visits=n,compute_guides_per_core=k)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--widths',type=int,nargs='+',default=[24,48,64])
    ap.add_argument('--gains',type=float,nargs='+',default=[20,22,24])
    ap.add_argument('--branches',type=int,nargs='+',default=[2,3,4])
    ap.add_argument('--edge',type=float,nargs='+',default=[0.]);ap.add_argument('--loss',type=float,default=.2)
    ap.add_argument('--up',type=int,default=8);ap.add_argument('--seed',type=int,default=261126)
    ap.add_argument('--iters',type=int,default=12);ap.add_argument('--cols',type=int,default=12)
    ap.add_argument('--jitter-ps',type=float,default=0.)
    a=ap.parse_args()
    for n in a.widths:
        for k in a.branches:
            for g in a.gains:
                for e in a.edge:
                    print(json.dumps(example(n,k,g,a.seed,a.iters,a.loss,e,columns=a.cols,up=a.up,jitter=a.jitter_ps),allow_nan=False),flush=True)
