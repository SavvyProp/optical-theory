"""One paid guard protects the continuously operating prefilter, SOA, and postfilter.

The raw idler is copied into two consecutive periods at half energy each. The
filters and SOA operate on the whole train before one final capture. Electrical
extraction includes both amplified periods and all transmitted finite-filter tails.
"""
import numpy as np
from tile_packet import Tile,HPJ,band,group_delay


class GuardLine(Tile):
    def __init__(self,c,w,device):
        super().__init__({**c,'rx':'duplicate'},w,device)
        self.copies=int(c.get('egress_copies',2));fs=self.fs;self.rxlevel=self.copies**-.5
        self.periods=self.copies+4;self.begin=fs;self.end=self.begin+self.copies*fs
        self.nt=self.periods*fs;f=np.fft.fftfreq(self.nt)*fs
        bp=self.bo;ba=(self.k-1)/2+c.get('post_bwp',self.c['bwp'])
        self.capture_advance=c.get('egress_advance',0.)
        self.fband=band(self.axis,self.k,bp,self.c['order'],0.)
        self.post=band(self.axis,self.k,ba,self.c['after_order'],self.capture_advance)
        self.extband=band(f,self.k,bp,self.c['order'],0.)
        self.extpost=band(f,self.k,ba,self.c['after_order'],0.)
        self.compile(w)
        edge=c.get('wrap_edge_ps',.5)*self.c['pitch']/1000
        d=np.minimum((np.arange(fs)+.5)/fs,1-(np.arange(fs)+.5)/fs)
        self.repeat_edge=np.sin(.5*np.pi*np.minimum(1.,d/edge)) if edge else 1.
        edge=c.get('output_shutter_edge_ps',.5)*self.c['pitch']/1000
        self.gate=np.sin(.5*np.pi*np.minimum(1.,d/edge)) if edge else 1.

    def amplifier(self,raw,state,rng):
        v,m,fs=raw.shape;c=self.c;nt=self.nt
        z=np.zeros((v,m,nt),complex)
        z[:,:,self.begin:self.end]=np.tile(raw*self.repeat_edge*self.rxlevel,(1,1,self.copies))
        pre=np.fft.ifft(np.fft.fft(z,axis=-1)*self.extband,axis=-1)
        gain=np.exp(state)[:,:,None]; e=abs(pre)**2*(self.bright*HPJ/fs)
        acc=np.cumsum(e,axis=-1);sat=c['sat_pj']; out=sat*np.log1p(gain*np.expm1(acc/sat))
        ge=np.maximum(1.,np.divide(np.diff(out,axis=-1,prepend=0),e,
                      out=np.broadcast_to(gain,e.shape).copy(),where=e>1e-16))
        delta=out[:,:,-1]-acc[:,:,-1]
        issue=c.get('issue_ps',(self.slot+1)*c['clock_ps']+1000/c['pitch'])
        rho=.35**(issue/1200);maximum=min(c['cap_gain'],c['gain']+c['trim'])*np.log(10)/10
        state=maximum+(state-delta/sat-maximum)*rho
        clean=np.fft.ifft(np.fft.fft(pre*np.sqrt(ge),axis=-1)*self.extpost,axis=-1)
        k=self.end-fs+round(self.capture_advance*fs);sl=slice(k,k+fs)
        sigma=np.sqrt(fs*c['nsp']*(ge-1)/(2*self.bright))
        added=sigma*(rng.normal(size=pre.shape)+1j*rng.normal(size=pre.shape))
        noise=np.fft.ifft(np.fft.fft(added,axis=-1)*self.extpost,axis=-1)
        ase=HPJ*c['nsp']*float(np.mean(ge[:,:,sl]-1))*np.sum(abs(self.extpost)**2)*m/self.periods
        spill=(np.sum(abs(clean)**2)-np.sum(abs(clean[:,:,sl])**2))/max(1e-24,np.sum(abs(clean[:,:,sl])**2))
        y=(clean[:,:,sl]+noise[:,:,sl])*self.gate
        return y,clean[:,:,sl]*self.gate,state,float(np.mean(delta.sum(1))/.121),ase/.121,float(spill)
