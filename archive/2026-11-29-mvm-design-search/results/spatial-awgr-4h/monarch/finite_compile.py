"""Fit finite causal optical waveforms in the allowed physical pump address space.

An independent signed dense matrix supplies the target. Each linear complex
adjoint uses the actual route, available Fourier pump mask and finite impulse
response of the terminal gates. The resulting masks are then propagated by the
separate depleted RK4 and saturating-amplifier model.
"""
import numpy as np
from causal_tile import CausalTile


class JointCausalTile(CausalTile):
    def __init__(self,c,w,device):
        super().__init__(c,w,device)
        self.compile_report=[]
        if c.get('cg_steps',0)>0:
            self.fit_causal(w)

    def causal_op(self,x,adj=False):
        def filt(x,h,dup,gate,reverse):
            fs=self.fs;nt=self.periods*fs
            ext=np.zeros((len(x),nt),complex)
            half=2**-.5 if dup else 1.
            if reverse:
                ext[:,2*fs:3*fs]=x*gate
                y=np.fft.ifft(np.fft.fft(ext,axis=-1)*h.conj(),axis=-1)
                val=y[:,2*fs:3*fs]
                if dup:val=(val+y[:,fs:2*fs])*self.join_edge
                return val*half
            if dup:
                z=x*self.join_edge*half
                ext[:,fs:2*fs]=z;ext[:,2*fs:3*fs]=z
            else:ext[:,2*fs:3*fs]=x
            z=np.fft.ifft(np.fft.fft(ext,axis=-1)*h,axis=-1)
            return z[:,2*fs:3*fs]*gate
        args=[(self.extband,self.duplicates_pre,self.pre_edge),(self.extpost,self.duplicates_post,self.pulse_edge)]
        if adj:args=args[::-1]
        for h,dup,gate in args:x=filt(x,h,dup,gate,adj)
        return x

    def fit_causal(self,w,correction=None):
        c=self.c;fs=self.fs;m=self.m;slot=self.slot; d=self.d
        extra=c.get('cg_extra_bins',4)
        rel=np.arange(-extra,self.fmax+self.k+extra)
        if ((2*self.fmax+2*extra)*c['pitch']/1000>6.5+1e-12 or 2*self.fmax+2*extra+1>c.get('pump_cap',256)):
            raise ValueError('Finite guard program exceeds pump budget')
        target=self.encode(w.T)
        arr=self.input(self.encode(np.eye(self.n)))/self.norm
        for q in range(m):
            ins=np.empty((slot,self.n,fs),complex)
            for t in range(m*self.tours):
                g=(q-t)%m
                for l in range(d):
                    idx=t*d+l
                    z=arr[:,g]
                    if l:z=np.fft.ifft(np.fft.fft(z,axis=-1)*self.dshift[l],axis=-1)
                    trans=self.guidepass**(slot-1)
                    if d>1:trans*=10**(-c['phase_loss_db']*idx/20)
                    ins[idx]=z.conj()*trans*self.port*np.sqrt(self.gain)
            def fwd(a):
                coeff=np.zeros((slot,fs),complex);coeff[:,rel%fs]=a
                p=np.fft.ifft(coeff,axis=-1)*fs
                return self.causal_op(np.einsum('it,iat->at',p,ins))
            def back(y):
                z=self.causal_op(y,True)
                p=np.einsum('at,iat->it',z,ins.conj())
                return np.fft.fft(p,axis=-1)[:,rel%fs]
            coeff=np.fft.fft(np.stack([p[q] for p in self.pumps]),axis=-1)[:,rel%fs]/fs
            truth=target[:,q];y=fwd(coeff)
            norm=np.vdot(truth,truth).real
            ridge=c.get('ridge',.001)*np.vdot(y,y).real/max(1e-24,np.vdot(coeff,coeff).real)
            resid=truth-y if correction is None else correction[:,q].copy()
            anchor=0. if correction is None else coeff.copy()
            grad=back(resid)-ridge*(coeff-anchor);p=grad.copy()
            gg=np.vdot(grad,grad).real
            before=float(np.sqrt(np.vdot(resid,resid).real/norm))
            opow=np.vdot(coeff,coeff).real
            for _ in range(c['cg_steps']):
                if gg<1e-24:break
                ap=fwd(p)
                step=gg/max(1e-30,np.vdot(ap,ap).real+ridge*np.vdot(p,p).real)
                coeff+=step*p;resid-=step*ap
                grad=back(resid)-ridge*(coeff-anchor)
                new=np.vdot(grad,grad).real
                p=grad+(new/gg)*p;gg=new
            after=float(np.sqrt(np.vdot(resid,resid).real/norm))
            powratio=float(np.vdot(coeff,coeff).real/max(1e-24,opow))
            self.compile_report.append(dict(before=before,after=after,power_ratio=powratio))
            spec=np.zeros((slot,fs),complex);spec[:,rel%fs]=coeff
            waves=np.fft.ifft(spec,axis=-1)*fs
            for idx in range(slot):self.pumps[idx][q]=waves[idx]
