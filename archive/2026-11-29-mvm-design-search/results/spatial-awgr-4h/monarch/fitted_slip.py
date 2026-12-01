"""Finite compiled native envelopes on the passive fixed-slip folded Fourier ring.

This model fits accessible high-comb coefficients to all physical finite ports.
Every source is propagated on the full 2T ring through all visits in the loaded
solver; every idler and depleted return pump remains local. A hardware-probe
version charges N probes per matrix separately from a modeled offline compile.
"""
import numpy as np
from scipy.linalg import hadamard
from slipping_ring import SlippingRing
from tapered_fit import TaperedFit


class FittedSlip(SlippingRing):
    causal_op=TaperedFit.causal_op
    def __init__(self,c,w,device):
        super().__init__(c,w,device);fs=self.fs;k=self.k
        d=np.minimum((np.arange(fs)+.5)/fs,1-(np.arange(fs)+.5)/fs)
        width=c.get('native_edge_ps',1.5)*self.c['pitch']/1000
        self.env=np.sin(np.pi/2*np.minimum(1,d/width)) if width else np.ones(fs)
        self.env/=np.mean(self.env**2)**.5
        carrier=np.exp(2j*np.pi*np.arange(k)[:,None]*np.arange(fs)/fs)*self.env
        self.tones=self.native_phase[:,:,None]*carrier[None]
        herm=self.tones.conj().swapaxes(1,2);self.gram=self.tones@herm/fs;self.dual=herm@np.linalg.inv(self.gram)/fs
        self.gate=self.edge(fs,c.get('output_shutter_edge_ps',1.5))
        self.basisin=self.extended(self.encode(np.eye(self.n)))/self.norm
        self.loaded_history=[];self.fit_errors=[]
        if c.get('cg_steps',0):self.fit(w)
        for i in range(c.get('loaded_epochs',0)):
            rng=np.random.default_rng(device+148117+i);n=self.n
            if n&(n-1):x=np.linalg.qr(rng.normal(size=(n,n)))[0]*np.sqrt(n)
            else:
                x=hadamard(n)*rng.choice([-1,1],size=n);x=x[:,rng.permutation(n)]
            target=self.encode(x@w.T);clean=np.empty_like(target)
            for k in range(0,n,8):
                v=x[k:k+8];raw,_,_=self.flow(self.encode(v),None,None,rng,training=True)
                st=np.full((len(v),self.m),min(self.c['cap_gain'],self.c['gain']+self.c['trim'])*np.log(10)/10)
                _,clean[k:k+len(v)],_,_,_,_=self.amplifier(raw,st,rng)
            res=target-clean;self.loaded_history.append(float(np.linalg.norm(res)/np.linalg.norm(target)))
            self.fit(w,c.get('loaded_step',.65)*np.einsum('ab,aqt->bqt',x,res)/n)

    def encode(self,x):return np.einsum('vmk,mkt->vmt',x.reshape(-1,self.m,self.k),self.tones)
    def decode(self,x):return np.einsum('vmt,mtk->vmk',x,self.dual).reshape(len(x),self.n)

    def fit(self,w,delta=None):
        c=self.c;m=self.m;fs=self.fs;extra=c.get('cg_extra_bins',3)
        u=np.arange(-extra,self.fmax+self.k+extra);truth=self.encode(w.T)
        if 2*self.fmax+1+2*extra>c.get('pump_cap',516) or (2*self.fmax+2*extra)*self.c['pitch']>6500:raise ValueError('Fitted ring aperture exceeds budget')
        for q in range(m):
            inp=[];scale=self.port*np.sqrt(self.gain)*self.guidepass**(self.slot-1)
            for t in range(self.slot):
                g=(q-t)%m;head=fs-self.slips[t,q]
                inp.append(self.basisin[:,g,head:head+fs].conj()*scale)
            I=np.stack(inp)
            def forward(v):
                p=np.zeros((self.slot,fs),complex);p[:,u%fs]=v
                return self.causal_op(np.einsum('it,iat->at',np.fft.ifft(p,axis=-1)*fs,I))
            def adjoint(v):
                y=self.causal_op(v,True);p=np.einsum('at,iat->it',y,I.conj())
                return np.fft.fft(p,axis=-1)[:,u%fs]
            cf=np.fft.fft(np.stack([h[q] for h in self.pumps]),axis=-1)[:,u%fs]/fs
            y=forward(cf);res=truth[:,q]-y if delta is None else delta[:,q].copy();n=np.linalg.norm(truth[:,q]);before=np.linalg.norm(res)/n
            reg=c.get('ridge',.001)*np.vdot(y,y).real/max(1e-25,np.vdot(cf,cf).real);anchor=0. if delta is None else cf.copy()
            g=adjoint(res)-reg*(cf-anchor);p=g.copy();gg=np.vdot(g,g).real
            for _ in range(c.get('cg_steps',12)):
                if gg<1e-24:break
                a=forward(p);mx=gg/max(1e-24,np.vdot(a,a).real+reg*np.vdot(p,p).real)
                cf+=mx*p;res-=mx*a;g=adjoint(res)-reg*(cf-anchor);z=np.vdot(g,g).real;p=g+(z/gg)*p;gg=z
            self.fit_errors.append((float(before),float(np.linalg.norm(res)/n)))
            z=np.zeros((self.slot,fs),complex);z[:,u%fs]=cf;wave=np.fft.ifft(z,axis=-1)*fs
            for t in range(self.slot):self.pumps[t][q]=wave[t]
