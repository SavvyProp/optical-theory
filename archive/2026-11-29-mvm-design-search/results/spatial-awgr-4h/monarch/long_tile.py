"""Finite smooth native packets across the true causal AWGR and output filters.

One native pulse of length L frequency periods carries fixed total input
photons per matrix coordinate. Its pump extends over L periods and the SOA
sees the corresponding L-fold noise-time bandwidth. Every sample is handed
to the next multiplier. Polyphase power normalization keeps even a tapered
finite temporal port exactly orthogonal on its native tooth spacing.
"""
import numpy as np
from tile_packet import Tile,HPJ,band,group_delay


class LongTile(Tile):
    def __init__(self,c,w,device):
        config={**c,'wrapper':'direct','rx':'direct'}
        super().__init__(config,w,device)
        L=self.period_count=config.get('period_count',2);self.fs0=self.fs
        if L<1:raise ValueError('A native packet requires a positive length')
        self.fs=fs=L*self.fs0;self.xgrid=(np.arange(fs)+.5)/self.fs0
        t=self.xgrid/L
        shape=c.get('pulse_shape','sin')
        if shape=='sin':g=np.sin(np.pi*t)
        elif shape=='hann':g=np.sin(np.pi*t)**2
        elif shape=='tukey':g=np.sin(.5*np.pi*np.minimum(1.,np.minimum(t,1-t)/c.get('roll',.25)))
        elif shape=='rectangle':g=np.ones(fs)
        else:raise ValueError(shape)
        norm=np.mean(g.reshape(L,-1)**2,axis=0)**.5
        self.envelope=(g.reshape(L,-1)/norm).ravel()
        self.cb=np.arange(self.k)*L
        self.axis=np.fft.fftfreq(fs)*self.fs0
        self.car=np.exp(2j*np.pi*(self.s*np.arange(self.m))[:,None]*np.arange(fs)/self.fs0)
        self.dshift=np.exp(-2j*np.pi*self.axis[:,None]*np.arange(self.d)[None,:]/config['den']).T if 'den' in config else np.exp(-2j*np.pi*self.axis[:,None]*np.arange(self.d)[None,:]/self.c['den']).T
        self.pumps=[np.tile(p,(1,L)) for p in self.pumps]
        self.slope/=L; self.norm/=np.sqrt(L)
        self.periods=4;self.ct=fs
        self.ff=np.fft.fftfreq(self.periods*fs)*self.fs0
        self.fine=self.awgr.transfer(self.ff)
        self.cut=round(self.fs0*getattr(self.awgr,'aperture',(self.m-1)/self.m)/2)
        self.extband=band(self.ff,self.k,self.bo,self.c['order'],group_delay(self.bo,self.c['order']))
        self.extpost=band(self.ff,self.k,self.bo,self.c['after_order'],group_delay(self.bo,self.c['after_order']))
        self.c['issue_ps']=(self.slot+1)*self.c['clock_ps']+1000/self.c['pitch']*L
        if self.c['clock_ps']<1000/self.c['pitch']*L+4:raise ValueError('Loop clock cannot contain the native packet')

    def encode(self,x):
        spec=np.zeros((len(x),self.m,self.fs),complex)
        spec[:,:,self.cb]=x.reshape(-1,self.m,self.k)*self.chirp
        return np.fft.ifft(spec,axis=-1)*self.fs*self.envelope

    def decode(self,y):
        spec=np.fft.fft(y*self.envelope,axis=-1)/self.fs
        return (spec[:,:,self.cb]/self.chirp).reshape(len(y),self.n)

    def input(self,raw):
        v,m,fs=raw.shape
        ext=np.zeros((v,m,self.periods*fs),complex)
        ext[:,self.wire,fs:2*fs]=raw*self.car
        z=np.fft.fft(ext,axis=-1)
        routed=np.fft.ifft(np.einsum('ijf,vjf->vif',self.fine,z),axis=-1)
        return routed[:,:,fs+self.cut:2*fs+self.cut]*self.norm*self.port
