"""Native raised-edge spatial WDM packets and loaded finite-pump compilation.

Each coordinate uses a specific rail and tooth with the same finite envelope
at the input and output. The Gram matrix of tapered carrier functions can be
nonidentity. Its measured dual is used only for reporting local gain. The next
stage gets the entire optical waveform, including non-native residuals.
"""
import numpy as np
from tile_packet import Tile,band,group_delay
from fir_terminal import FIRTile
from finite_compile import JointCausalTile


class TaperedFit(FIRTile):
    def __init__(self,c,w,device):
        super().__init__(c,w,device)
        fs=self.fs;k=self.k
        width=c.get('native_edge_ps',1.)*self.c['pitch']/1000
        d=np.minimum((np.arange(fs)+.5)/fs,1-(np.arange(fs)+.5)/fs)
        self.env=np.sin(np.pi/2*np.minimum(1,d/width))**c.get('edge_power',1.) if width else np.ones(fs)
        self.env/=np.sqrt(np.mean(abs(self.env)**2))
        carrier=np.exp(2j*np.pi*np.arange(k)[:,None]*np.arange(fs)/fs)*self.env
        self.tones=self.native_phase[:,:,None]*carrier[None,:,:]
        herm=self.tones.conj().swapaxes(1,2);self.gram=self.tones@herm/fs
        self.dual=herm@np.linalg.inv(self.gram)/fs
        width=c.get('output_shutter_edge_ps',.5)*self.c['pitch']/1000
        self.gate=np.sin(np.pi/2*np.minimum(1,d/width)) if width else np.ones(fs)
        if c.get('filter_style','fir')=='butter':
            f=self.axis;ext=np.fft.fftfreq(self.periods*fs)*fs
            pre=c.get('order',4);post=c.get('after_order',4);bp=self.bo;ba=(k-1)/2+c.get('post_bwp',self.c['bwp'])
            self.fband=band(f,k,bp,pre,group_delay(bp,pre));self.post=band(f,k,ba,post,group_delay(ba,post))
            self.extband=band(ext,k,bp,pre,group_delay(bp,pre));self.extpost=band(ext,k,ba,post,group_delay(ba,post))
        self.compile(w);self.compile_report=[]
        if c.get('cg_steps',0)>0:JointCausalTile.fit_causal(self,w)

    def encode(self,x):
        return np.einsum('vmk,mkt->vmt',x.reshape(len(x),self.m,self.k),self.tones)

    def decode(self,raw):
        return np.einsum('vmt,mtk->vmk',raw,self.dual).reshape(len(raw),self.n)

    def causal_op(self,x,adj=False):
        fs=self.fs;h=self.extband*self.extpost;nt=self.periods*fs
        z=np.zeros((len(x),nt),complex);sl=slice(self.ct,self.ct+fs)
        z[:,sl]=x*self.gate if adj else x
        y=np.fft.ifft(np.fft.fft(z,axis=-1)*(h.conj() if adj else h),axis=-1)[:,sl]
        return y if adj else y*self.gate
