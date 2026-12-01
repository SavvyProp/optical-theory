"""Loaded pump-mask correction using calibration probes at operating brightness.

A randomized orthogonal frame of N independent calibration probes estimates the
component of loaded error linear in the incoming signed vector. A matrix-free
weak Jacobian then updates only physically reachable complex pump teeth. The
nonlinear solver and amplifier are evaluated again after each correction.
Independent holdout matrices and input vectors are used for reported scores.
"""
import numpy as np
from scipy.linalg import hadamard
from tapered_fit import TaperedFit
from finite_compile import JointCausalTile


class LoadedTaper(TaperedFit):
    def __init__(self,c,w,device):
        super().__init__(c,w,device)
        self.loaded_history=[];n=self.n;m=self.m;fs=self.fs
        if c.get('record_initial',False):self.initial_pumps=np.asarray(self.pumps).copy()
        rng=np.random.default_rng(device+3451327)
        for e in range(c.get('loaded_epochs',1)):
            if (n&(n-1))==0:
                x=hadamard(n)*rng.choice([-1,1],size=n)
                x=x[:,rng.permutation(n)]
            else:
                x=np.linalg.qr(rng.normal(size=(n,n)))[0]*np.sqrt(n)
            amp=c.get('calibration_brightness_ratio',1.)**.5;x=x*amp
            target=self.encode(x@w.T);actual=np.empty_like(target);batch=8
            for begin in range(0,n,batch):
                current=self.encode(x[begin:begin+batch]);v=len(current)
                raw,_,_=self.flow(current,None,None,rng,training=True)
                state=np.full((v,m),min(self.c['cap_gain'],self.c['gain']+self.c['trim'])*np.log(10)/10)
                _,clean,_,_,_,_=self.amplifier(raw,state,rng);actual[begin:begin+v]=clean
            residual=target-actual
            relative=np.linalg.norm(residual)/np.linalg.norm(target)
            bias=np.einsum('ab,aqt->bqt',x,residual)/(n*amp**2)
            self.loaded_history.append(float(relative))
            JointCausalTile.fit_causal(self,w,c.get('loaded_step',.65)*bias)
