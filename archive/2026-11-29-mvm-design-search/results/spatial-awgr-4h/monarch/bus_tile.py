"""Shared coarse AWGR combination, one loaded SOA, and native AWGR redistribution.

No spectral projection is applied between the two physical stages. Input and
output support a rail-local or a fixed frequency-dependent spatial basis.
The analog common bus filter covers the full frequency chart, including gaps.
"""
import numpy as np
from tile_packet import Tile,HPJ,band,group_delay
from routed_compiler import Fabric,SpectralRouter,compile_masks,perturb


class BusTile(Tile):
    def compile(self,w):
        c=self.c;m=self.m;s=self.s;k=self.k;fs=self.fs
        if k!=m or self.d!=1 or s<k or fs<4*self.fmax+8:
            raise ValueError('Routed bus requires square one-shot tile and adequate temporal Nyquist sampling')
        fine=SpectralRouter(m,loss_db=c['awgr_db'],arm_phase=self.awgr.arm_phase,
                            delay_fraction_error=self.awgr.arm_delay_error_periods)
        mux=SpectralRouter(m,loss_db=c.get('mux_db',1.),flat=c.get('flat_mux',False),
                           ring_loss_db=c.get('ring_db',.02))
        dem=SpectralRouter(m,loss_db=c.get('demux_db',1.),flat=c.get('flat_demux',True),
                           ring_loss_db=c.get('ring_db',.02))
        mux=perturb(mux,self.rngdev,phase_rms=c.get('mux_phase_rms',.08))
        dem=perturb(dem,self.rngdev,phase_rms=c.get('demux_phase_rms',.04))
        self.fab=Fabric(s,fine,mux,dem,c.get('native','local'))
        drift=c.get('coarse_drift_rms',0.)
        self.actual=Fabric(s,fine,perturb(mux,self.rngdev,phase_rms=drift),
                           perturb(dem,self.rngdev,phase_rms=drift),self.fab.native)
        f=self.freqs.ravel()
        v=self.fab.output_map(f)
        self.basis=v/np.linalg.norm(v,axis=0,keepdims=True)
        self.buswidth=self.fmax/2+c.get('bus_pad',5.)
        self.busorder=c.get('bus_order',6)
        self.dmux=c.get('mux_advance', (m-1)/(2*m*s))
        self.ddem=c.get('demux_advance',1./s if dem.flat else (m-1)/(2*m*s))
        self.periods=6
        self.eguard=c.get('bus_wrapper','causal')
        e=.5 if self.eguard=='duplicate' else 1.
        norm=self.txlevel*np.sqrt(e)*self.port**2*np.sqrt(self.gain)*self.guidepass**(m-1)
        h=self.bush(f)*np.exp(2j*np.pi*f*(self.dmux+self.ddem))
        ph=self.native_phase.ravel()
        actual_target=w*(ph/h)[:,None]*ph[None,:]
        u,mask=compile_masks(actual_target,self.fab,penalty=c.get('ridge',0.))
        self.physical_router_modules=[m,m,m]
        self.global_pumps=u
        program=np.zeros((m,m,fs),complex)
        max_teeth=0
        for q in range(m):
            for g in range(m):
                v=mask[:,q,g]/norm
                max_teeth=max(max_teeth,int(np.sum(abs(v)>1e-10)))
                program[(q-g)%m,q,(u-s*q)%fs]=v
        self.max_teeth=max_teeth
        self.pumps=list(np.fft.ifft(program,axis=-1)*fs)
        self.nt=fs*(self.periods if self.eguard!='periodic' else 1)
        self.ff=np.fft.fftfreq(self.nt)*fs
        self.hmux=self.actual.mux_map(self.ff)*np.exp(2j*np.pi*self.ff*self.dmux)
        self.hdem=self.actual.output_map(self.ff)*np.exp(2j*np.pi*self.ff*self.ddem)*self.bush(self.ff)
        self.negative_car=np.exp(-2j*np.pi*(s*np.arange(m))[:,None]*np.arange(self.nt)/fs)
        self.broad_modes=np.sum(abs(self.bush(self.ff))**2)*fs/self.nt

    def bush(self,f):
        return band(f,self.fmax+1,self.buswidth,self.busorder,group_delay(self.buswidth,self.busorder))

    def encode(self,x):
        if self.fab.native=='local':return super().encode(x)
        n=self.n;fs=self.fs;f=self.freqs.ravel()
        x=x*(self.native_phase.ravel())
        coeff=np.zeros((len(x),self.m,fs),complex)
        for p in range(self.m):
            coeff[:,p,(f-self.s*p)%fs]=x*self.basis[p]
        return np.fft.ifft(coeff,axis=-1)*fs

    def decode(self,y):
        spec=np.fft.fft(y,axis=-1)/self.fs
        if self.fab.native=='local':return (spec[:,:,:self.k]/self.native_phase).reshape(len(y),self.n)
        f=self.freqs.ravel()
        found=np.zeros((len(y),self.n),complex)
        for p in range(self.m):
            found+=spec[:,p,(f-self.s*p)%self.fs]*self.basis[p].conj()
        return found/self.native_phase.ravel()

    def amplifier(self,raw,state,rng):
        fs=self.fs;c=self.c;m=self.m;nt=self.nt
        glob=raw*self.car
        if self.eguard=='periodic':
            ext=glob; start=0
        else:
            ext=np.zeros((len(raw),m,nt),complex)
            ext[:,:,fs:2*fs]=glob
            if self.eguard=='duplicate':
                ext[:,:,2*fs:3*fs]=glob
                ext/=np.sqrt(2)
                start=2*fs
            else:start=fs
        sel=np.fft.ifft(np.einsum('qf,vqf->vf',self.hmux,np.fft.fft(ext,axis=-1)),axis=-1)
        # Independent amplifiers are an alternative layout. This common SOA
        # sees all selected bus light and its full integrated energy.
        gain=np.exp(state[:,0])[:,None]
        power=abs(sel)**2*self.bright*HPJ/fs
        accum=np.cumsum(power,axis=-1);sat=c['sat_pj']
        out=sat*np.log1p(gain*np.expm1(accum/sat))
        ge=np.maximum(1.,np.divide(np.diff(out,axis=-1,prepend=0),power,
                    out=np.broadcast_to(gain,power.shape).copy(),where=power>1e-16))
        delta=out[:,-1]-accum[:,-1]
        issue=c.get('issue_ps',(self.slot+1)*c['clock_ps']+1000/c['pitch'])
        rho=.35**(issue/1200);maximum=min(c['cap_gain'],c['gain']+c['trim'])*np.log(10)/10
        state=maximum+(state-delta[:,None]/sat-maximum)*rho
        bus=sel*np.sqrt(ge)
        clean=np.fft.ifft(self.hdem[None,:,:]*np.fft.fft(bus,axis=-1)[:,None,:],axis=-1)*self.negative_car
        sigma=np.sqrt(fs*c['nsp']*(ge-1)/(2*self.bright))
        eta=sigma*(rng.normal(size=bus.shape)+1j*rng.normal(size=bus.shape))
        added=np.fft.ifft(self.hdem[None,:,:]*np.fft.fft(eta,axis=-1)[:,None,:],axis=-1)*self.negative_car
        use=slice(start,start+fs)
        spill=float(max(0,np.sum(abs(clean)**2)-np.sum(abs(clean[:,:,use])**2))/
                    max(1e-30,np.sum(abs(clean[:,:,use])**2)))
        edge=c.get('output_shutter_edge_ps',.5)*c['pitch']/1000
        dist=np.minimum((np.arange(fs)+.5)/fs,1-(np.arange(fs)+.5)/fs)
        window=np.sin(np.pi/2*np.minimum(1.,dist/edge)) if edge else 1.
        y=(clean[:,:,use]+added[:,:,use])*window
        ase=HPJ*c['nsp']*float(np.mean(ge[:,use]-1))*self.broad_modes
        return y,clean[:,:,use]*window,state,float(delta.mean()/.121),float(ase/.121),spill
