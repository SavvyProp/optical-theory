"""Causal finite-window terminal filtering and optically duplicated guard audit.

The pulse before each filter has finite support in real time. A duplicated
guard sends half the incoming optical energy into each of two consecutive
packets; only one output period is captured. Each finite time gate and its
clock is a priced device. Register SOAs only amplify the captured prefilter
period. Periodic terminal filtering is a diagnostic, separate from this model.
"""
from tile_packet import Tile, HPJ, band, group_delay
import numpy as np


class CausalTile(Tile):
    def __init__(self, c, weights, device):
        # Tile constructs the base transfer and native encodings. Reset the
        # complex frequency responses before compiling the causal program.
        cc=dict(c)
        super().__init__(cc,weights,device)
        c=self.c; fs=self.fs; k=self.k
        self.duplicates_pre=c.get('pre_guard','duplicate')=='duplicate'
        self.duplicates_post=c.get('post_guard','direct')=='duplicate'
        self.rxlevel=2**(-.5*(self.duplicates_pre+self.duplicates_post))
        self.periods=6
        f=np.fft.fftfreq(self.periods*fs)*fs
        bp=self.bo
        ba=(k-1)/2+c.get('post_bwp',c['bwp'])
        if c['after_order']==0:ba=max(1.,ba)
        # Centered capture for a direct native period. Duplicated guard can
        # use a causal last T; all-pass native phase is programmed optically.
        dp=0. if self.duplicates_pre else group_delay(bp,c['order'])
        da=0. if self.duplicates_post else group_delay(ba,c['after_order'])
        self.fband=band(self.axis,k,bp,c['order'],dp)
        self.post=band(self.axis,k,ba,c['after_order'],da)
        self.extband=band(f,k,bp,c['order'],dp)
        self.extpost=band(f,k,ba,c['after_order'],da)
        self.pulse_edge=self._edge(c.get('output_shutter_edge_ps',.5))
        self.pre_edge=self._edge(c.get('pre_shutter_edge_ps',.5))
        self.join_edge=self._edge(c.get('wrap_edge_ps',.5))
        self.compile(weights)

    def _edge(self,width):
        d=np.minimum(self.xgrid+.5/self.fs,1-self.xgrid-.5/self.fs)
        return np.sin(.5*np.pi*np.minimum(1.,d/(width*self.c['pitch']/1000))) if width else np.ones(self.fs)

    def _windowfilter(self,x,h,dup):
        v,m,fs=x.shape;nt=self.periods*fs
        ext=np.zeros((v,m,nt),complex)
        t1=fs if dup else 2*fs
        ext[:,:,t1:t1+fs]=x/np.sqrt(2) if dup else x
        if dup:ext[:,:,t1+fs:t1+2*fs]=x/np.sqrt(2)
        if dup:ext[:,:,t1:t1+2*fs]*=np.tile(self.join_edge,2)
        y=np.fft.ifft(np.fft.fft(ext,axis=-1)*h,axis=-1)
        use=y[:,:,2*fs:3*fs]
        spill=float((np.sum(abs(y)**2)-np.sum(abs(use)**2))/max(1e-24,np.sum(abs(use)**2)))
        return use,spill

    def amplifier(self,raw,state,rng):
        c=self.c;fs=self.fs;m=self.m
        pre,pre_spill=self._windowfilter(raw,self.extband,self.duplicates_pre)
        pre*=self.pre_edge
        power=abs(pre)**2*self.bright*HPJ/fs
        accum=np.cumsum(power,axis=-1);gain=np.exp(state)[:,:,None]
        sat=c['sat_pj'];out=sat*np.log1p(gain*np.expm1(accum/sat))
        ge=np.maximum(1.,np.divide(np.diff(out,axis=-1,prepend=0),power,
                    out=np.broadcast_to(gain,power.shape).copy(),where=power>1e-16))
        delta=out[:,:,-1]-accum[:,:,-1]
        issue=c.get('issue_ps',(self.slot+1)*c['clock_ps']+1000/c['pitch'])
        rho=.35**(issue/1200)
        maximum=min(c['cap_gain'],c['gain']+c['trim'])*np.log(10)/10
        state=maximum+(state-delta/sat-maximum)*rho
        soa=pre*np.sqrt(ge)
        clean,post_spill=self._windowfilter(soa,self.extpost,self.duplicates_post)
        # Continuous ASE in the bandwidth of the chosen postfilter. Model its
        # temporal correlation by filtering actual noise in a guard record.
        ge_mean=np.mean(ge,axis=-1)
        shape=(*pre.shape[:-1],self.periods*fs)
        eta=(rng.normal(size=shape)+1j*rng.normal(size=shape))*np.sqrt(
            fs*c['nsp']*(ge_mean[...,None]-1)/(2*self.bright))
        ase_field=np.fft.ifft(np.fft.fft(eta,axis=-1)*self.extpost,axis=-1)[:,:,2*fs:3*fs]
        # A post-guard is conditional on duplicating BOTH amplified signal and
        # its ASE; the emitted noise after such a guard has matched repetition.
        if self.duplicates_post:
            eta=(rng.normal(size=pre.shape)+1j*rng.normal(size=pre.shape))*np.sqrt(fs*c['nsp']*(ge-1)/(2*self.bright))
            ase_field,_=self._windowfilter(eta,self.extpost,True)
        ase=HPJ*c['nsp']*np.mean(ge-1)*np.sum(abs(self.extpost)**2)*m/self.periods
        y=(clean+ase_field)*self.pulse_edge
        self.pre_spill=pre_spill
        return y,clean*self.pulse_edge,state,float(np.mean(delta.sum(1))/.121),float(ase/.121),post_spill
