"""Learn per-tooth SFG controls from complete simulated basis operators, then test unseen columns."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

from inverse_program import (make_program, pump_pj, field, relative, sampled_noise, PORT_PHOTONS, PHOTON_PJ, SOA,
                             COUPLING, best_branches)
from grouped_circular import DATA_HOP_DB, IDLER_HOP_DB
from resident_pump_energy import PumpRead, MVMCall, ReturnPath, evaluate

torch.set_num_threads(1)
torch.set_num_interop_threads(1)

class BasisLink:
    def __init__(self, n, groups, g, upsample, split_power=.5):
        self.n=n;self.groups=groups;self.g=g;self.up=upsample;self.t=n*upsample
        self.data=torch.fft.ifft(torch.eye(n,dtype=torch.complex128),n=self.t)*self.t*np.sqrt(split_power/len(groups))
        self.rawpos=torch.arange(2*n-1); self.g=g
    def __call__(self,spec):
        combined=torch.zeros((self.n,2*self.n-1),dtype=spec.dtype)
        phase=2*torch.pi*self.rawpos/self.n
        pvec=torch.fft.ifft(spec,n=self.t)*self.t
        c=torch.cos(pvec.abs())
        s=pvec*torch.sinc(pvec.abs()/torch.pi)
        off=0
        for length in self.groups:
            d=self.data; a=torch.zeros_like(d)
            for j in range(off,off+length):
                d,a = d*c[j]-a*s[j].conj(), a*c[j]+d*s[j]
                if j+1 < off+length:
                    d=d*10**(-DATA_HOP_DB/20); a=torch.roll(a,-self.up,1)*10**(-IDLER_HOP_DB/20)
            off+=length
            bins=torch.fft.fft(a)[:,:2*self.n-1]/self.t
            # Using exponential with complex128 avoids roundoff in high bin numbers.
            corr=torch.exp(-1j*(off-1)*2*torch.pi*self.rawpos.to(torch.float64)/self.n)
            combined=combined+bins*corr[None,:]/np.sqrt(len(self.groups))
        folded=combined[:,:self.n]+torch.nn.functional.pad(combined[:,self.n:],(0,1))
        return folded.T*np.sqrt(self.g/2)

def solve(w,k,slope,g,iters,reg,lr,up=3,split_power=.5):
    initial=make_program(w,k,slope,g)
    lenses=[len(p) for _,p in initial]
    z0=COUPLING*np.sqrt(slope)*np.concatenate([p for _,p in initial])
    # Extra input power after efficient cyclic transport needs less pump.
    z0*=np.sqrt(.5/split_power)
    z=torch.as_tensor(z0).clone().requires_grad_()
    target=torch.from_numpy(w.copy())
    basis=BasisLink(len(w),lenses,g,up,split_power)
    checked=basis(z).detach().numpy()
    if split_power==.5:
        against=field(initial,np.eye(len(w)),slope,g,False,oversample=up).T
        assert relative(checked,against)<1e-10, relative(checked,against)
    z0sq=float(np.sum(abs(z0)**2)); w2=float(np.sum(abs(w)**2))
    optimizer=torch.optim.LBFGS([z],lr=lr,max_iter=iters,history_size=8,line_search_fn="strong_wolfe",tolerance_grad=2e-9,tolerance_change=1e-12)
    log=[];last=[None]
    def closure():
        optimizer.zero_grad()
        transfer=basis(z)
        mismatch=(transfer-target).abs().square().sum()/w2
        pen=z.abs().square().sum()/z0sq
        loss=mismatch+reg*pen
        loss.backward()
        log.append(float(mismatch.detach().sqrt()))
        return loss
    optimizer.step(closure)
    final=basis(z)
    zfit=z.detach().numpy()/ (COUPLING*np.sqrt(slope))
    sections=[]; off=0
    for length in lenses:
        sections.append((off+length-1, zfit[off:off+length].copy()));off+=length
    return sections,dict(evals=len(log),first=log[0],last=float(((final-target).abs().square().sum()/w2).detach().sqrt()),norm_ratio=float(np.sum(abs(zfit*COUPLING*np.sqrt(slope))**2)/z0sq))

def example(n,k,db,seed,iters=35,reg=1e-4,lr=.9,cols=12,up=3):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n])); mats=rng.normal(size=(2,n,n));mats/=np.linalg.norm(mats,axis=2,keepdims=True)
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(cols,n))
    g=10**(db/10);slope=4.
    p,h1=solve(mats[0],k,slope,g,iters,reg,lr,up);q,h2=solve(mats[1],k,slope,g,iters,reg,lr,up)
    target=x@mats[0].T;target2=target@mats[1].T
    y=field(p,x,slope,g,True);z=field(q,y,slope,g,True)
    nrng=np.random.default_rng(np.random.SeedSequence([seed,n,731]));yn=y+sampled_noise(nrng,y.shape,g)
    zn=field(q,yn,slope,g,True)+sampled_noise(nrng,y.shape,g)
    amp=n*PORT_PHOTONS*PHOTON_PJ*(1-1/g)/SOA;opt=pump_pj(p)
    timed=evaluate([MVMCall(j,n*n,amp,(PumpRead('W','v0',opt,.99),)) for j in range(17)],{'W':ReturnPath(.8)})
    return dict(width=n,branches=k,gain_db=db,seed=seed,columns=cols,iters=iters,reg=reg,lr=lr,upsample=up,
                fit=(h1,h2),single_det=relative(y,target),pair_det=relative(z,target2),pair_noisy=relative(zn,target2),
                expected_single_complex=np.sqrt((np.sum(abs(y-target)**2)+(g-1)/PORT_PHOTONS*y.size)/np.sum(abs(target)**2)),
                fresh_fj_mac=timed['fresh_wall_fj_per_mac'],same17_fj_mac=timed['wall_fj_per_mac'],
                pump_wall_pj=opt/.25,amp_wall_pj=amp,relative_depleted_vs_fixed=relative(y,field(p,x,slope,g,False)))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key,t,d in [('width',int,48),('branches',int,3),('gain',float,20),('seed',int,261126),('iterations',int,35),('reg',float,1e-4),('lr',float,.9),('columns',int,12),('upsample',int,3)]:
        ap.add_argument('--'+key,type=t,default=d)
    a=ap.parse_args()
    print(json.dumps(example(a.width,a.branches,a.gain,a.seed,a.iterations,a.reg,a.lr,a.columns,a.upsample),allow_nan=False))
