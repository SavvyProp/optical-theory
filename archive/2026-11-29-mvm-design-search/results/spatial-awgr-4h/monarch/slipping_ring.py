"""Fixed relative optical flight between a 2T travelling signal and T idler cohorts.

Every full tour the same input group advances by the programmed Fourier phase
without a time-dependent phase bank. A real, finite extra input copy allows
all pumped T windows through the last visit. Each data sample survives outside
that window and keeps its own depletion/backaction inside previous windows.
"""
import numpy as np
from tile_packet import Tile,propagate,band,group_delay


class Straight:
    def __init__(self,m):self.m=m;self.aperture=0.;self.modules=[];self.path_db=0.
    def transfer(self,f):return np.broadcast_to(np.eye(self.m,dtype=complex)[:,:,None],(self.m,self.m,len(f)))


class SlippingRing(Tile):
    def make_router(self):
        if self.c.get('native_common',False):return Straight(self.m)
        if 'fine_radix' in self.c:
            from partial_fine import PartialFine
            return PartialFine(self.m,self.c['fine_radix'],self.c,self.rngdev)
        return super().make_router()

    def __init__(self,c,w,device):
        super().__init__({**c,'wrapper':'duplicate','rx':'direct','router_calibration':True},w,device)
        fs=self.fs;self.nt=(self.copies+3)*fs
        self.fine=self.awgr.transfer(np.fft.fftfreq(self.nt)*fs)
        if np.max(self.slips)>fs:raise ValueError('Fixed phase progression exceeds one physical guard copy')
        if self.c['clock_ps']<2*1000/self.c['pitch']+8:raise ValueError('2T circulating data record does not fit')
        self.gate2=self.edge(2*fs,self.c.get('source_2T_gate_edge_ps',1.5))
        self.joins=self.edge(fs,self.c.get('wrap_edge_ps',.5))

    def edge(self,n,width):
        dist=np.minimum(np.arange(n)+.5,n-(np.arange(n)+.5))/self.fs
        return np.sin(.5*np.pi*np.minimum(1.,dist/(width*self.c['pitch']/1000))) if width else 1.

    def compile(self,w):
        m,k,s,d=self.m,self.k,self.s,self.d;fs=self.fs;c=self.c
        self.copies=2+int(np.ceil(getattr(self.awgr,'aperture',(m-1)/m)-1e-12))
        seam=c.get('seam',False);unit=(1 if seam else m)*c['den']
        if fs%unit:raise ValueError('Samples must resolve the fixed temporal slip')
        self.shiftbins=fs//unit;self.txlevel=1/np.sqrt(self.copies)
        t=np.arange(m*d)[:,None];q=np.arange(m)[None,:];g=(q-t)%m
        self.slips=((g+t-q)//m*self.shiftbins) if seam else np.broadcast_to(t*self.shiftbins,(m*d,m))
        fr=self.freqs.ravel();fu=np.unique((fr[:,None]+np.arange(k)).ravel())
        if c.get('native_common',False):
            self.compile_common(w);return
        response=self.awgr.transfer(fr)[:,self.wire[np.arange(len(fr))//k],np.arange(len(fr))]
        ret=np.zeros((m*d,m,fs),complex);self.max_fit_resid=0.;self.max_condition=1.
        guard=c.get('guard',0)
        for q in range(m):
            time=(q-np.arange(m))%m+m*np.arange(d)[:,None]
            wave=np.exp(2j*np.pi*fr[:,None,None]*self.slips[time,q][None,:,:]/fs)*response.conj().T[:,None,:]
            wave=wave.reshape(len(fr),m*d)
            for u in fu:
                r=u-fr;cols=np.flatnonzero((r>=-guard)&(r<k+guard));rr=r[cols];ok=(rr>=0)&(rr<k)
                a=wave[cols];goal=np.zeros(len(cols),complex)
                normalization=self.txlevel*self.port**2*np.sqrt(self.gain)*self.guidepass**(self.slot-1)
                pair=self.pair_gain(fr[cols[ok]],rr[ok]) if hasattr(self,'pair_gain') else 1.
                goal[ok]=w[q*k+rr[ok],cols[ok]]*self.native_phase.ravel()[cols[ok]]*self.native_phase[q,rr[ok]]/(pair*normalization*self.fband[rr[ok]]*self.post[rr[ok]])
                sol=np.linalg.pinv(a,rcond=1e-10)@goal
                self.max_fit_resid=max(self.max_fit_resid,float(np.max(abs(a@sol-goal))))
                ret[time.ravel(),q,u%fs]=sol
        self.pumps=list(np.fft.ifft(ret,axis=-1)*fs)

    def compile_common(self,w):
        m,k,fs=self.m,self.k,self.fs;c=self.c
        if not c.get('seam',False) or c['den']!=k:raise ValueError('Analytic common chart uses one fixed T/K seam')
        self.max_fit_resid=0.;self.max_condition=1.
        spectral=np.zeros((self.slot,m,fs),complex);j=np.arange(k)
        norm=self.txlevel*self.port**2*np.sqrt(self.gain)*self.guidepass**(self.slot-1)
        for q in range(m):
            for p in range(m):
                at=(q-p)%m+m*j;offset=int(p>q)
                for u in range(2*k-1):
                    r=u-j;ok=(r>=0)&(r<k);want=np.zeros(k,complex)
                    pair=self.pair_gain(j[ok],r[ok]) if hasattr(self,'pair_gain') else 1.
                    want[ok]=w[q*k+r[ok],p*k+j[ok]]*self.native_phase[q,r[ok]]*self.native_phase[p,j[ok]]/(pair*norm*self.fband[r[ok]]*self.post[r[ok]])
                    want*=np.exp(-2j*np.pi*j*offset/k)
                    spectral[at,q,u]=np.fft.fft(want)/k
        self.pumps=list(np.fft.ifft(spectral,axis=-1)*fs)

    def extended(self,raw):
        v,m,fs=raw.shape;C=self.copies
        data=np.zeros((v,m,self.nt),complex)
        data[:,self.wire,fs:(C+1)*fs]=np.tile(raw*self.car*self.joins,(1,1,C))*self.txlevel
        y=np.fft.ifft(np.einsum('ijf,vjf->vif',self.fine,np.fft.fft(data,axis=-1)),axis=-1)
        return y[:,:,(C-1)*fs:(C+1)*fs]*self.gate2*self.norm*self.port

    def flow(self,raw,ret,mean,rng,training=False):
        c=self.c;fs=self.fs;v=len(raw);m=self.m
        s=self.extended(raw);i=np.zeros((v,m,fs),complex);new=[];energy=incident=left=0.
        fiber=self.return_filter(v,rng,ret is None) if not training else None
        if c.get('model_clear',False) and hasattr(self,'last_clear') and not training:
            leak=10**(-c['reset_db']/20);s+=leak*self.last_clear[0];i+=leak*self.last_clear[1]
        for t,mask in enumerate(self.pumps):
            if ret is None or c['reads']==1:
                pp=np.broadcast_to(mask,(v,m,fs)).copy();drive=mask if c['reads']==1 else mask/np.sqrt(1-c['coupler']**2)
            else:
                top=mask-self.refamp*mean[t];pp=self.refamp*self.shifted_return(ret[t],fiber)*np.exp(1j*rng.normal(0,c['return_phase'],(v,m,1)))+top
                drive=top/np.sqrt(1-c['coupler']**2)
            energy+=np.sum(abs(drive)**2)/fs;incident+=np.sum(abs(pp)**2)/(v*fs)
            ix=fs-self.slips[t,:,None]+np.arange(fs)[None,:]
            sig=np.ascontiguousarray(s[:,np.arange(m)[:,None],ix]);i=np.ascontiguousarray(i);pp=np.ascontiguousarray(pp)
            self.evolve(sig,i,pp)
            if hasattr(self,'passive_unpumped'):s*=self.passive_unpumped
            s[:,np.arange(m)[:,None],ix]=sig
            left+=np.sum(abs(pp)**2)/(v*fs);new.append(pp.mean(axis=0) if training else pp)
            if t<self.slot-1:
                s*=self.guidepass*np.exp(1j*rng.normal(0,0 if training else c['lap_phase'],(v,m,1)))
                i*=self.guidepass*np.exp(1j*rng.normal(0,0 if training else c['lap_phase'],(v,m,1)))
                s=np.roll(s,1,axis=1)
        if c.get('model_clear',False) and not training:self.last_clear=(s.copy(),i.copy())
        return i*(self.port/self.norm),new,dict(pump_pJ=energy/(self.slope*.25),depletion=(incident-left)/max(1e-20,incident))
