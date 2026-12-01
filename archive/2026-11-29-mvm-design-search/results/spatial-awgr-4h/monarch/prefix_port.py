"""Common native cyclic prefix across cascading spatial-WDM MVMs.

The optical native frame is P identical consecutive comb packets, normalized to
unchanged total energy per logical coordinate. A causal AWGR consumes the native
prefix. The nonlinear site stores one full properly routed T. One C-replica
output train protects the prefilter, actual SOA, and postfilter; its last P
physical periods leave as the native output. No filtered/normalized handoff.
"""
import numpy as np
from tile_packet import Tile,HPJ,band


class PrefixPort(Tile):
    def __init__(self,c,w,device):
        cc={**c,'wrapper':'duplicate','rx':'duplicate'}
        super().__init__(cc,w,device)
        self.P=int(cc.get('native_copies',2));self.C=int(cc.get('outer_copies',self.P+1))
        aperture=getattr(self.awgr,'aperture',(self.m-1)/self.m)
        if self.P<1+np.ceil(aperture-1e-12):raise ValueError('Native prehistory too short for physical fine AWGR')
        if self.C<self.P:raise ValueError('Egress must form the complete repeated native waveform')
        fs=self.fs;k=self.k
        self.rxlevel=(self.P/self.C)**.5;self.txlevel=1/np.sqrt(self.P)
        self.periods=self.C+4;self.nt=self.periods*fs
        self.ext_freq=np.fft.fftfreq(self.nt)*fs
        self.fine=self.awgr.transfer(self.ext_freq)
        self.fband=band(self.axis,k,self.bo,cc.get('order',4),0.)
        ba=(k-1)/2+cc.get('post_bwp',self.c['bwp'])
        self.post=band(self.axis,k,ba,self.c['after_order'],0.)
        self.extband=band(self.ext_freq,k,self.bo,self.c['order'],0.)
        self.extpost=band(self.ext_freq,k,ba,self.c['after_order'],0.)
        self.compile(w)
        self.c['issue_ps']=cc.get('issue_ps',(self.slot+1)*cc.get('clock_ps',200.)+1000/self.c['pitch']*self.P)
        self.gate=self.edge(self.P*fs,cc.get('output_shutter_edge_ps',.5))
        self.mult=self.edge(fs,cc.get('wrap_edge_ps',.5))

    def edge(self,n,width):
        dist=np.minimum(np.arange(n)+.5,n-(np.arange(n)+.5))/self.fs
        return np.sin(.5*np.pi*np.minimum(1.,dist/(width*self.c['pitch']/1000))) if width else 1.

    def encode(self,x):
        return np.tile(super().encode(x),(1,1,self.P))/np.sqrt(self.P)

    def decode(self,raw):
        a=raw.reshape(len(raw),self.m,self.P,self.fs).sum(axis=2)/np.sqrt(self.P)
        return (np.fft.fft(a,axis=-1)[:,:,:self.k]/self.fs/self.native_phase).reshape(len(a),self.n)

    def input(self,raw):
        v,m,frames=raw.shape;fs=self.fs
        if frames!=fs*self.P:raise ValueError('Wrong native input frame length')
        ext=np.zeros((v,m,self.nt),complex)
        ext[:,self.wire,fs:fs+frames]=raw*np.tile(self.car,(1,self.P))
        z=np.einsum('ijf,vjf->vif',self.fine,np.fft.fft(ext,axis=-1))
        y=np.fft.ifft(z,axis=-1)
        return y[:,:,self.P*fs:(self.P+1)*fs]*self.norm*self.port

    def amplifier(self,raw,state,rng):
        c=self.c;m=self.m;fs=self.fs;nt=self.nt;C=self.C;P=self.P
        ext=np.zeros((len(raw),m,nt),complex)
        ext[:,:,fs:(C+1)*fs]=np.tile(raw*self.mult,(1,1,C))/np.sqrt(C)
        pre=np.fft.ifft(np.fft.fft(ext,axis=-1)*self.extband,axis=-1)
        gain=np.exp(state)[:,:,None];e=abs(pre)**2*self.bright*HPJ/fs;sat=c['sat_pj']
        acc=np.cumsum(e,axis=-1);out=sat*np.log1p(gain*np.expm1(acc/sat))
        ge=np.maximum(1.,np.divide(np.diff(out,axis=-1,prepend=0),e,
                    out=np.broadcast_to(gain,e.shape).copy(),where=e>1e-16))
        delta=out[:,:,-1]-acc[:,:,-1];rho=.35**(c['issue_ps']/1200)
        maximum=min(c['cap_gain'],c['gain']+c['trim'])*np.log(10)/10
        state=maximum+(state-delta/sat-maximum)*rho
        clean=np.fft.ifft(np.fft.fft(pre*np.sqrt(ge),axis=-1)*self.extpost,axis=-1)
        sl=slice((C+1-P)*fs,(C+1)*fs)
        sigma=np.sqrt(fs*c['nsp']*(ge-1)/(2*self.bright))
        eta=sigma*(rng.normal(size=pre.shape)+1j*rng.normal(size=pre.shape))
        noise=np.fft.ifft(np.fft.fft(eta,axis=-1)*self.extpost,axis=-1)
        ase=HPJ*c['nsp']*float(np.mean(ge[:,:,sl]-1))*np.sum(abs(self.extpost)**2)/self.periods*m*P
        spill=(np.sum(abs(clean)**2)-np.sum(abs(clean[:,:,sl])**2))/max(1e-24,np.sum(abs(clean[:,:,sl])**2))
        return (clean[:,:,sl]+noise[:,:,sl])*self.gate,clean[:,:,sl]*self.gate,state,float(np.mean(delta.sum(axis=1))/.121),float(ase/.121),float(spill)
