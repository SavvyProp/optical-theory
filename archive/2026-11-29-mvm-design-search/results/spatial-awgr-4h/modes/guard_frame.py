"""All pump coefficients jointly optimized for finite unguarded or partially guarded inputs.

Only the Q=2K-1 supplied high carriers are available in each visit. An arbitrary
weak native KxK matrix is fitted through the actual finite output filter. The
adjoint maps the full 3T analog error back into those same supplied teeth.
"""
from dataclasses import dataclass
import json,math,warnings
import numpy as np
from scipy.sparse.linalg import LinearOperator,cg
from weak import HERE

class Frame:
    def __init__(self,k,mode,oversample=5,far=.16,nonnative=.3,pad=3.,roll=2.):
        self.k=k;self.q=2*k-1;self.f=f=oversample*k;self.mode=mode;self.far=far;self.nonnative=nonnative
        t=(np.arange(f)+.5)/f;self.t=t;self.mid=slice(f,2*f);j=np.arange(k)
        center=.5 if mode.startswith('center') else 0.
        dx=j/k-center;rel=t[None,:]-dx[:,None];core=(rel>=0)&(rel<1.)
        if mode=='center single' or mode=='positive single':self.window=core.astype(float)
        elif mode=='center three':self.window=np.where(core,math.sqrt(.55),math.sqrt(.225))
        elif mode.startswith('positive two '):
            a=float(mode.rsplit(' ',1)[-1]);self.window=np.where(core,math.sqrt(a),math.sqrt(1-a))
        else:raise ValueError(mode)
        # Half-sample timing changes the phase origin of every supplied tone.
        self.pump_phase=np.exp(1j*np.pi*np.arange(self.q)/f)
        self.mod=np.exp(-2j*np.pi*j[:,None]*(t+center))
        freq=np.fft.fftfreq(3*f,1/f);self.h=np.sin(np.pi/2*np.clip(((k-1)/2+pad+roll-abs(freq-(k-1)/2))/roll,0,1))
    def passive(self,y):return np.fft.ifft(np.fft.fft(y,axis=-1)*self.h,axis=-1)
    def project(self,y):
        z=np.zeros_like(y);s=np.fft.fft(y[:,self.mid],axis=-1);s[:,self.k:]=0;z[:,self.mid]=np.fft.ifft(s,axis=-1);return z
    def weigh(self,y):
        z=y*self.far;z[:,self.mid]=self.nonnative*y[:,self.mid];return z+(1-self.nonnative)*self.project(y)
    def forward(self,a):
        r=self.f*np.fft.ifft(a*self.pump_phase,n=self.f,axis=-1)
        central=self.mod*(self.k*np.fft.ifft(self.window*r,axis=0))
        y=np.zeros((self.k,3*self.f),complex);y[:,self.mid]=central
        return self.passive(y)
    def adjoint(self,y):
        mid=self.passive(y)[:,self.mid];r=np.fft.fft(mid*self.mod.conj(),axis=0)*self.window
        return np.fft.fft(r,axis=-1)[:,:self.q]*self.pump_phase.conj()
    def simulate(self,seed=75109,reg=.008,steps=90):
        rng=np.random.default_rng(seed);k,f,q=self.k,self.f,self.q
        W=rng.normal(size=(k,k))/math.sqrt(k);Y=np.zeros((k,3*f),complex)
        Y[:,self.mid]=W.T@np.exp(2j*np.pi*np.arange(k)[:,None]*self.t)
        x=rng.normal(size=(k,q))+1j*rng.normal(size=(k,q));y=rng.normal(size=Y.shape)+1j*rng.normal(size=Y.shape)
        l=np.vdot(self.forward(x),y);r=np.vdot(x,self.adjoint(y));check=abs(l-r)/max(1.,abs(l))
        lam=reg*k*f
        def fun(a):return (self.adjoint(self.weigh(self.weigh(self.forward(a.reshape(k,q)))))+lam*a.reshape(k,q)).ravel()
        diag=lam+k*f*np.mean(abs(self.window)**2,axis=1,keepdims=True)
        S=LinearOperator((k*q,k*q),matvec=fun,dtype=complex)
        M=LinearOperator(S.shape,matvec=lambda a:(a.reshape(k,q)/diag).ravel(),dtype=complex)
        rhs=self.adjoint(self.weigh(self.weigh(Y))).ravel();num=[0]
        val,info=cg(S,rhs,M=M,rtol=3e-7,maxiter=steps,callback=lambda _:num.__setitem__(0,num[0]+1));a=val.reshape(k,q);Z=self.forward(a);err=Z-Y;norm=np.linalg.norm(Y)
        return dict(k=k,mode=self.mode,noise_or_depletion=False,adjoint_error=check,relative_normal_residual=float(np.linalg.norm(fun(val)-rhs)/np.linalg.norm(rhs)),cg_status=int(info),iterations=num[0],reg=reg,far_weight=self.far,nonnative_weight=self.nonnative,
                    full_central_rms=float(np.linalg.norm(err[:,self.mid])/norm),native_rms=float(np.linalg.norm(self.project(err))/norm),
                    full_spill_ratio=float((np.linalg.norm(Z)**2-np.linalg.norm(Z[:,self.mid])**2)/norm**2),
                    peak_pump=float(np.max(abs(f*np.fft.ifft(a*self.pump_phase,n=f,axis=-1)))),
                    effective_pump_energy_ratio_to_ideal_lossless=float(np.sum(abs(a)**2)*k/np.sum(abs(W)**2)))

def run():
    path=HERE/'guard-frame.jsonl';found=set()
    if path.exists():found={(r['k'],r['mode'],r['reg'],r['far_weight'],r['nonnative_weight']) for r in map(json.loads,path.open())}
    with path.open('a',buffering=1) as fp:
        for k in (8,16,32,64):
            for mode in ('positive two 0.5','center single','positive single','center three','positive two 0.7'):
                for reg,far,nat in ((.005,.35,.7),(.0003,.10,.15),(.02,.3,.7)):
                    if (k,mode,reg,far,nat) in found:continue
                    x=Frame(k,mode,far=far,nonnative=nat).simulate(reg=reg,steps=100)
                    fp.write(json.dumps(x,separators=(',',':'))+'\n')
if __name__=='__main__':run()
