"""Share a single spatial-mode SOA among 2, 4 or 8 time-separated WDM packets."""
import math
import numpy as np
from weak import HPJ
from wrappers import rotation

class SerialSOA:
    def __init__(self,ring):
        c=ring.c;self.c=c;self.size=g=c.soa_group;self.banks=b=ring.m//g
        if g not in (2,4,8) or ring.m%g:raise ValueError('Native rails must group into complete 2/4/8-lane serial SOA banks')
        self.sep=round(c.tdm_gap_ps*ring.fs/ring.T)
        self.gap=self.sep/ring.fs*ring.T
        if self.gap < ring.T+2*c.edge_ps or g*self.gap>ring.issue_ns*1000:
            raise ValueError('Time multiplexer cannot fit reconfiguration or drain before the following vector')
        self.levels=int(math.log2(g))
        self.pre=self.post=10**(-c.tdm_loss_db*self.levels/20)
        self.size_samples=count=(g-1)*self.sep+3*ring.fs
        self.location=ring.fs+np.arange(g)*self.sep
        f=np.fft.fftfreq(count,1/ring.fs);mid=(ring.k-1)/2
        self.filter=np.sin(np.pi/2*np.clip((mid+c.terminal_pad+c.terminal_roll-np.abs(f-mid))/c.terminal_roll,0,1))
        # Bandwidth-normalized photon modes in one active native packet.
        self.filter_modes=float(np.sum(self.filter**2)/(count/ring.fs))
        self.ro=np.array([.35**(self.gap/1200)]*(g-1)+[.35**((ring.issue_ns*1000-(g-1)*self.gap)/1200)])
        # Linear gain correction for the expected depletion of the common gain
        # reservoir before a given timed lane, obtained from the declared
        # unit-row, unit-RMS launch distribution and measured device recovery.
        dep=ring.k*c.bright*HPJ/(self.post**2*c.sat_pj)
        lost=0.;self.deficit=np.empty(g)
        for _ in range(64):
            for j in range(g):
                self.deficit[j]=lost
                lost=self.ro[j]*(lost+dep)
        self.program_factor=np.tile(np.exp(.5*c.tdm_comp*self.deficit)/(self.pre*self.post),b)
        u=np.arange(3*ring.fs)/ring.fs-1
        guard=.5*(self.gap/ring.T-1)
        main=np.sin(rotation(u+guard,c.edge_ps/ring.T))*np.cos(rotation(u-1-guard,c.edge_ps/ring.T))
        # Far from the assigned clock port, include the finite native output
        # transfer of the deepest switching tree path in the rejected window.
        leaks=10**(-c.tdm_extinction_db/20)
        self.gate=main+1j*leaks*(1-main)

    def amplify(self,ring,pre,state,rng):
        c=self.c;fs=ring.fs;st=len(pre);grp=self.size;b=self.banks
        common=state.reshape(st,b,grp)[:,:,0]
        base_level=min(c.cap_db,c.gain_db+c.trim_db)*math.log(10)/10
        frame=np.zeros((st,b,self.size_samples),complex)
        gain=np.broadcast_to(np.exp(common)[...,None],frame.shape).copy()
        work_pj=0.;ase=0.
        for j,start in enumerate(self.location):
            x=pre[:,j::grp,ring.sl]*self.pre
            en=abs(x)**2*c.bright*HPJ/fs;acc=np.cumsum(en,axis=-1)
            if np.nanmax(acc/c.sat_pj)>100:return None,None,None,None,None
            G=np.exp(common)[...,None]
            extracted=c.sat_pj*np.log1p(G*np.expm1(acc/c.sat_pj))
            eff=np.maximum(1.,np.divide(np.diff(extracted,axis=-1,prepend=0.),en,out=np.broadcast_to(G,en.shape).copy(),where=en>1e-16))
            delta=extracted[...,-1]-acc[...,-1]
            frame[...,start:start+fs]=x*np.sqrt(eff);gain[...,start:start+fs]=eff
            common=base_level+(common-delta/c.sat_pj-base_level)*self.ro[j]
            end=self.location[j+1] if j<grp-1 else self.size_samples
            gain[...,start+fs:end]=np.exp(common)[...,None]
            work_pj+=np.mean(np.sum(delta,axis=1))/.121
            ase+=HPJ*c.nsp*self.filter_modes*np.mean(np.sum(np.mean(eff-1,axis=-1),axis=1))/.121
        clean=np.fft.ifft(np.fft.fft(frame,axis=-1)*self.filter,axis=-1)
        raw=clean
        if c.noise:
            added=c.nsp-.5 if c.vacuum else c.nsp
            z=(rng.normal(size=gain.shape)+1j*rng.normal(size=gain.shape))*np.sqrt(fs*added*np.maximum(0.,gain-1)/(2*c.bright))
            raw=clean+np.fft.ifft(np.fft.fft(z,axis=-1)*self.filter,axis=-1)
        clean_ports=np.empty_like(pre);raw_ports=np.empty_like(pre)
        for j,start in enumerate(self.location):
            section=slice(start-fs,start+2*fs)
            clean_ports[:,j::grp]=self.post*self.gate*clean[...,section]
            raw_ports[:,j::grp]=self.post*self.gate*raw[...,section]
        next_state=np.repeat(common[...,None],grp,axis=-1).reshape(state.shape)
        return raw_ports,clean_ports,next_state,work_pj,ase
