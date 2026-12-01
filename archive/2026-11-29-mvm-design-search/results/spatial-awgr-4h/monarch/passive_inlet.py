"""Capture both temporal halves of a direct causal AWGR; fit an extended pump.

The logical port is one tapered T packet with native tooth spacing Delta. A
physically passive AWGR maps it into a causal record of length <2T. All of this
record remains in the rotating registers. A shaped 2T DFG pump and the physical
output filters synthesize one native T. The extra pump grid is priced at Delta/2.
"""
import numpy as np
from scipy.linalg import hadamard
from tile_packet import HPJ,band,group_delay
from tapered_fit import TaperedFit


class FullInlet(TaperedFit):
    def __init__(self,c,w,device):
        super().__init__({**c,'cg_steps':0,'wrapper':'direct','rx':'direct'},w,device)
        self.logical_samples=F=self.fs;self.fs=2*F;self.source_grid_scale=2;self.slope/=2
        if self.d!=1 or self.m>8:raise ValueError('Full-record inlet uses one physical one-shot AWGR')
        self.axis=np.fft.fftfreq(self.fs)*F;self.ct=F;self.nt=6*F
        self.cut=round(c.get('native_center_T',.45)*F)+self.ct
        self.extf=np.fft.fftfreq(self.nt)*F;self.hin=self.awgr.transfer(self.extf)
        bp=self.bo;ba=(self.k-1)/2+c.get('post_bwp',self.c['bwp'])
        self.hpre=band(self.extf,self.k,bp,c['order'],group_delay(bp,c['order']))
        self.hpost=band(self.extf,self.k,ba,c['after_order'],group_delay(ba,c['after_order']))
        def extend(a):
            # Use the complete illuminated 2T register. The seed is passive;
            # CG can independently update its half-grid coefficients.
            return np.tile(a,(1,2))
        self.pumps=[extend(p) for p in self.pumps]
        self.c['cg_steps']=c.get('cg_steps',12);self.loaded_history=[]
        self.basis=self.input(self.encode(np.eye(self.n)))/self.norm
        self.fit(w)
        rng=np.random.default_rng(device+245171)
        for _ in range(c.get('loaded_epochs',0)):
            n=self.n
            if n&(n-1):x=np.linalg.qr(rng.normal(size=(n,n)))[0]*np.sqrt(n)
            else:x=hadamard(n)*rng.choice([-1,1],n);x=x[:,rng.permutation(n)]
            truth=self.encode(x@w.T);sim=np.empty_like(truth)
            for b in range(0,n,8):
                xx=x[b:b+8];raw,_,_=self.flow(self.encode(xx),None,None,rng,training=True)
                state=np.full((len(xx),self.m),min(self.c['cap_gain'],self.c['gain']+self.c['trim'])*np.log(10)/10)
                sim[b:b+len(xx)]=self.amplifier(raw,state,rng)[1]
            delta=truth-sim;self.loaded_history.append(float(np.linalg.norm(delta)/max(1e-30,np.linalg.norm(truth))))
            self.fit(w,self.c.get('loaded_step',.65)*np.einsum('ba,bqt->aqt',x,delta)/n)

    def input(self,raw):
        F=self.logical_samples;ext=np.zeros((*raw.shape[:-1],self.nt),complex);ext[:,self.wire,self.ct:self.ct+F]=raw*self.car
        spectrum=np.einsum('ijf,vjf->vif',self.hin,np.fft.fft(ext,axis=-1));y=np.fft.ifft(spectrum,axis=-1)
        return y[:,:,self.ct:self.ct+2*F]*self.norm*self.port

    def wave(self,u,h,sl,back=False):
        F=self.logical_samples;ext=np.zeros((*u.shape[:-1],self.nt),complex)
        sender=slice(self.ct,self.ct+2*F);receiver=slice(self.cut,self.cut+F)
        if back:sender,receiver=receiver,sender
        ext[...,sender]=u*self.gate if back else u
        v=np.fft.ifft(np.fft.fft(ext,axis=-1)*(h.conj() if back else h),axis=-1)[...,receiver]
        return v if back else v*self.gate

    def fit(self,w,residue=None):
        m=self.m;F=self.logical_samples;fs=self.fs;c=self.c;extra=c.get('cg_extra_bins',4)
        step=c.get('pump_bin_step',1);self.source_grid_scale=2
        rel=np.arange(-2*extra,2*(self.fmax+self.k-1+extra)+1,step)
        span=4*(self.fmax+extra)
        if span*c['pitch']/2>6500+1e-9 or span//step+1>c.get('pump_cap',516):raise ValueError('Full-record physical pump cap')
        target=self.encode(w.T);h=self.hpre*self.hpost
        for q in range(m):
            inds=(q-np.arange(m))%m
            I=self.basis[:,inds].transpose(1,0,2).conj()*self.port*np.sqrt(self.gain)*self.guidepass**(m-1)
            def fw(x):
                z=np.zeros((m,fs),complex);z[:,rel%fs]=x;return self.wave(np.einsum('it,iat->at',np.fft.ifft(z,axis=-1)*fs,I),h,None)
            def ad(y):return np.fft.fft(np.einsum('at,iat->it',self.wave(y,h,None,True),I.conj()),axis=-1)[:,rel%fs]
            cf=np.fft.fft(np.stack([p[q] for p in self.pumps]),axis=-1)[:,rel%fs]/fs
            plain=fw(cf);e=target[:,q]-plain if residue is None else residue[:,q].copy()
            ridge=c.get('ridge',.001)*np.vdot(plain,plain).real/max(1e-24,np.vdot(cf,cf).real)
            anchor=0. if residue is None else cf.copy();g=ad(e)-ridge*(cf-anchor);p=g.copy();gg=np.vdot(g,g).real
            for _ in range(c['cg_steps']):
                if gg<1e-24:break
                a=fw(p);alpha=gg/max(1e-24,np.vdot(a,a).real+ridge*np.vdot(p,p).real);cf+=alpha*p;e-=alpha*a
                g=ad(e)-ridge*(cf-anchor);new=np.vdot(g,g).real;p=g+new/gg*p;gg=new
            zz=np.zeros((m,fs),complex);zz[:,rel%fs]=cf;v=np.fft.ifft(zz,axis=-1)*fs
            for t in range(m):self.pumps[t][q]=v[t]

    def amplifier(self,raw,state,rng):
        c=self.c;F=self.logical_samples;z=np.zeros((*raw.shape[:-1],self.nt),complex);z[:,:,self.ct:self.ct+2*F]=raw
        pre=np.fft.ifft(np.fft.fft(z,axis=-1)*self.hpre,axis=-1)
        e=abs(pre)**2*self.bright*HPJ/F;acc=np.cumsum(e,axis=-1);gain=np.exp(state)[:,:,None];sat=c['sat_pj'];out=sat*np.log1p(gain*np.expm1(acc/sat))
        ge=np.maximum(1.,np.divide(np.diff(out,axis=-1,prepend=0),e,out=np.broadcast_to(gain,e.shape).copy(),where=e>1e-16));delta=out[:,:,-1]-acc[:,:,-1]
        rho=.35**(c['issue_ps']/1200);mx=min(c['cap_gain'],c['gain']+c['trim'])*np.log(10)/10;state=mx+(state-delta/sat-mx)*rho
        clean=np.fft.ifft(np.fft.fft(pre*np.sqrt(ge),axis=-1)*self.hpost,axis=-1)
        sig=np.sqrt(F*c['nsp']*(ge-1)/(2*self.bright));eta=sig*(rng.normal(size=z.shape)+1j*rng.normal(size=z.shape));noise=np.fft.ifft(np.fft.fft(eta,axis=-1)*self.hpost,axis=-1)
        sl=slice(self.cut,self.cut+F);ase=HPJ*c['nsp']*np.mean(ge[:,:,sl]-1)*np.sum(abs(self.hpost)**2)*self.m/(self.nt/F)
        spill=(np.sum(abs(clean)**2)-np.sum(abs(clean[:,:,sl])**2))/max(1e-30,np.sum(abs(clean[:,:,sl])**2))
        return (clean[:,:,sl]+noise[:,:,sl])*self.gate,clean[:,:,sl]*self.gate,state,float(np.mean(delta.sum(1))/.121),float(ase/.121),float(spill)
