"""Spatial nonconjugating BS-FWM tiles; both return pumps and Kerr phase are explicit.

The four-mode selector and optional opposite-sign Kerr segments are conditional
components. A hardware result is not inferred from an ideal phase-balanced case.
"""
import ctypes,hashlib,os,subprocess,tempfile
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy.linalg import hadamard
from tile_packet import HERE,HPJ
from tapered_fit import TaperedFit

src=HERE/'fourwave.c';digest=hashlib.sha256(src.read_bytes()).hexdigest()[:14];so=f'/tmp/optical-awgr-fwm-{digest}.so'
if not os.path.exists(so):
    fd,tmp=tempfile.mkstemp(suffix='.so');os.close(fd)
    subprocess.run(['cc','-O3','-std=c99','-shared','-fPIC',str(src),'-o',tmp,'-lm'],check=True);os.replace(tmp,so)
MIX=ctypes.CDLL(so).fourwave;arr=ndpointer(dtype=np.complex128,flags='C_CONTIGUOUS');MIX.argtypes=[ctypes.c_long,arr,arr,arr,arr,ctypes.c_double,ctypes.c_double,ctypes.c_int];MIX.restype=None


class FWMStage(TaperedFit):
    conjugates=False
    def __init__(self,c,w,device):
        self.gamma=np.pi/c.get('exchange_pJ',3.)
        sec=c.get('sections',1);self.frac={1:[1.],2:[.5,-.5],3:[.25,-.5,.25]}[sec]
        self.jam=10**(-c.get('junction_db',.10)/20)
        self.at=self.jam**(sec-1);self.work=sum(abs(d)*self.jam**(2*j) for j,d in enumerate(self.frac))
        super().__init__({**c,'cg_steps':0},w,device)
        self.c['cg_steps']=c.get('cg_steps',0);self.norm=np.sqrt(self.bright*HPJ)
        if self.k!=self.m or self.d!=1:raise ValueError('FWM local chart requires one-shot square tile')
        self.basis_in=self.input(self.encode(np.eye(self.n)))/self.norm
        if self.c['cg_steps']:self.fit(w)
        self.program_fields()
        self.loaded_history=[]
        for e in range(c.get('loaded_epochs',0)):
            rng=np.random.default_rng(device+91473+e);n=self.n
            if n&(n-1):x=np.linalg.qr(rng.normal(size=(n,n)))[0]*np.sqrt(n)
            else:x=hadamard(n)*rng.choice([-1,1],size=n);x=x[:,rng.permutation(n)]
            y=self.encode(x@w.T);clean=np.empty_like(y)
            for b in range(0,n,8):
                xx=x[b:b+8];raw,_,_=self.flow(self.encode(xx),None,None,rng,training=True)
                bias=np.full((len(xx),self.m),min(self.c['cap_gain'],self.c['gain']+self.c['trim'])*np.log(10)/10)
                _,clean[b:b+len(xx)],_,_,_,_=self.amplifier(raw,bias,rng)
            res=y-clean;self.loaded_history.append(float(np.linalg.norm(res)/np.linalg.norm(y)))
            self.pumps=list(self.effective);self.fit(w,c.get('loaded_step',.5)*np.einsum('ab,aqt->bqt',x,res)/n);self.program_fields()

    def compile(self,w):
        c=self.c;m,k,s,fs=self.m,self.k,self.s,self.fs;fr=self.freqs.ravel();W=w
        pu=np.unique((np.arange(k)[:,None]-fr).ravel());pidx=np.arange(self.n)//k
        H=self.awgr.transfer(fr)[:,self.wire[pidx],np.arange(self.n)]
        pulse=self.txlevel*self.port**2*np.sqrt(self.gain)*self.guidepass**(m-1)*self.at**m*self.work
        spec=np.zeros((m,m,fs),complex)
        for u in pu:
            rr=u+fr;ok=np.flatnonzero((rr>=0)&(rr<k));r=rr[ok];A=H[:,ok].T
            inv=np.linalg.pinv(A,rcond=1e-10)
            for q in range(m):
                target=W[q*k+r,ok]*self.native_phase[q,r]/self.native_phase.ravel()[ok]/(pulse*self.fband[r]*self.post[r]);coeff=inv@target
                spec[(q-np.arange(m))%m,q,u%fs]=coeff
        self.pumps=list(np.fft.ifft(spec,axis=-1)*fs)

    def fit(self,w,delta=None):
        m=self.m;fs=self.fs;c=self.c;extra=c.get('cg_extra_bins',4);rel=np.arange(-self.fmax-extra,self.k+extra);target=self.encode(w.T)
        scale=self.port*np.sqrt(self.gain)*self.guidepass**(m-1)*self.at**m*self.work
        for q in range(m):
            I=self.basis_in[:,(q-np.arange(m))%m].transpose(1,0,2)*scale
            def fwd(x):
                z=np.zeros((m,fs),complex);z[:,rel%fs]=x;h=np.fft.ifft(z,axis=-1)*fs
                return self.causal_op(np.einsum('it,iat->at',h,I))
            def back(y):return np.fft.fft(np.einsum('at,iat->it',self.causal_op(y,True),I.conj()),axis=-1)[:,rel%fs]
            cf=np.fft.fft(np.stack([p[q] for p in self.pumps]),axis=-1)[:,rel%fs]/fs
            z=fwd(cf);res=target[:,q]-z if delta is None else delta[:,q].copy()
            reg=c.get('ridge',.001)*np.vdot(z,z).real/max(1e-24,np.vdot(cf,cf).real);anchor=0. if delta is None else cf.copy()
            g=back(res)-reg*(cf-anchor);p=g.copy();gg=np.vdot(p,p).real
            for j in range(c['cg_steps']):
                if gg<1e-24:break
                a=fwd(p);step=gg/max(1e-24,np.vdot(a,a).real+reg*np.vdot(p,p).real);cf+=step*p;res-=step*a
                g=back(res)-reg*(cf-anchor);new=np.vdot(g,g).real;p=g+new/gg*p;gg=new
            z=np.zeros((m,fs),complex);z[:,rel%fs]=cf;v=np.fft.ifft(z,axis=-1)*fs
            for t in range(m):self.pumps[t][q]=v[t]

    def program_fields(self):
        H=np.asarray(self.pumps);self.effective=H.copy();mean=np.mean(abs(H)**2,axis=-1)
        if self.c.get('reference_rail','common')=='common':mean=np.full_like(mean,mean.mean())
        er=np.maximum(np.sqrt(mean)/self.gamma*self.c.get('ref_ratio',1.),1e-15)
        ref=np.sqrt(er)[:,:,None]*np.ones_like(H);self.references=list(ref);self.pumps=list(H/(self.gamma*ref))

    def flow(self,raw,ret,mean,rng,training=False):
        c=self.c;v=len(raw);m=self.m;fs=self.fs;s=self.input(raw);i=np.zeros_like(s);rt=[];cost=np.zeros(2);inc=left=0.
        if c.get('model_clear',False) and hasattr(self,'last_clear') and not training:
            eps=10**(-c['reset_db']/20);s+=eps*self.last_clear[0];i+=eps*self.last_clear[1]
        rcoef=c['coupler'];back=rcoef*10**(-c['pump_db']/20);rback=c.get('ref_coupler',rcoef)*10**(-c.get('reference_db',c['pump_db'])/20)
        for t in range(m):
            pulses=[];rr=[self.pumps[t],self.references[t]]
            for a,(mask,ref,coup) in enumerate(zip(rr,[back,rback],[rcoef,c.get('ref_coupler',rcoef)])):
                driving=mask if ret is None or c['reads']==1 else mask-ref*mean[t][a]
                if ret is None or c['reads']==1:P=np.broadcast_to(mask,(v,m,fs)).copy()
                else:P=driving+ref*ret[t][a]*np.exp(1j*rng.normal(0,c['return_phase'],(v,m,1)))
                charge=driving if c['reads']==1 else driving/np.sqrt(1-coup*coup)
                cost[a]+=np.sum(abs(charge)**2)/fs/.25;pulses.append(np.ascontiguousarray(P))
            p,r=pulses;inc+=np.sum(abs(p)**2)+np.sum(abs(r)**2)
            s=np.ascontiguousarray(s);i=np.ascontiguousarray(i)
            for j,d in enumerate(self.frac):
                sign=np.sign(d);p*=sign
                K=c.get('kerr',1.)*(1+c.get('kerr_mismatch',.05) if d<0 else 1.)
                MIX(p.size,s,i,p,r,self.gamma*d,K,max(2,round(c['steps']*abs(d))))
                p*=sign
                if j+1<len(self.frac):p*=self.jam;r*=self.jam;s*=self.jam;i*=self.jam
            left+=np.sum(abs(p)**2)+np.sum(abs(r)**2);rt.append((p.mean(axis=0),r.mean(axis=0)) if training else (p,r))
            if t<m-1:
                s=np.roll(s,1,axis=1)*self.guidepass*np.exp(1j*rng.normal(0,0 if training else c['lap_phase'],(v,m,1)))
                i*=self.guidepass*np.exp(1j*rng.normal(0,0 if training else c['lap_phase'],(v,m,1)))
        if c.get('model_clear',False) and not training:self.last_clear=(s.copy(),i.copy())
        return i*self.port/self.norm,rt,dict(pump_pJ=float(sum(cost)),weight_pJ=float(cost[0]),reference_pJ=float(cost[1]),depletion=1-left/max(1e-23,inc))
