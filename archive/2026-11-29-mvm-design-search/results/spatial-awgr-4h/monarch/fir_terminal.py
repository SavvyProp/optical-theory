"""Finite, coherent, per-rail transversal-filter terminal for staggered DFG orders.

Undesired idlers lie in groups separated by s whole bins. A finite-duration
coarse FIR with FSR m*s isolates the native group. Optical taps are passive via
sum(abs(h))<=1. A broadband non-periodic lowpass bounds the SOA acceptance.
"""
from functools import lru_cache
import numpy as np
from scipy.signal import remez
from tile_packet import Tile,band,group_delay


@lru_cache(maxsize=512)
def prototype(m,k,s,depth,style,beta):
    if depth==0:return np.array([1.])
    if style=='dirichlet':
        b=np.ones(m)/m;h=b
        for j in range(depth-1):h=np.convolve(h,b)
    elif style=='equiripple':
        L=m*depth+1
        # Frequency in cycles per elementary physical tap delay T/(m*s).
        edge=(k-1)/2+beta;stop=s-(k-1)/2-beta
        if stop<=edge:raise ValueError('No continuous stopband between adjacent groups')
        h=remez(L,[0,edge/(m*s),stop/(m*s),.5],[1,0],weight=[1.,2.],fs=1.,maxiter=200)
    elif style=='kaiser':
        L=m*depth+1;q=np.arange(L)-(L-1)/2
        h=np.sinc(q/m)*np.kaiser(L,beta)
    else:raise ValueError(style)
    return h/np.sum(abs(h))


def response(f,m,k,s,h,db):
    q=np.arange(len(h))-(len(h)-1)/2
    return np.sum(h*np.exp(-2j*np.pi*((f-(k-1)/2)/(m*s))[:,None]*q[None,:]),axis=1)*10**(-db/20)


class FIRTile(Tile):
    def __init__(self,c,w,device):
        super().__init__({**c,'rx':'direct'},w,device)
        m,k,s=self.m,self.k,self.s;w0=self.c['bwp'];style=c.get('fir_style','dirichlet')
        self.pre_h=prototype(m,k,s,c.get('pre_depth',1),style,c.get('fir_param',.45))
        self.post_h=prototype(m,k,s,c.get('post_depth',1),style,c.get('fir_param',.45))
        self.width=c.get('broad_width',1.5*k);self.broad_order=c.get('broad_order',3)
        bi=c.get('fir_stage_db',.4)
        def transfer(f):
            pre=response(f,m,k,s,self.pre_h,bi*c.get('pre_depth',1))
            post=response(f,m,k,s,self.post_h,bi*c.get('post_depth',1))
            post*=band(f,k,self.width,self.broad_order,group_delay(self.width,self.broad_order))
            return pre,post
        self.fband,self.post=transfer(self.axis)
        self.extband,self.extpost=transfer(np.fft.fftfreq(self.periods*self.fs)*self.fs)
        self.compile(w)
        self.fir_span_T=(len(self.pre_h)+len(self.post_h)-2)/(m*s)

if __name__=='__main__':
    from tile_packet import replay
    for style in ['dirichlet','equiripple','kaiser']:
        for t in [(1,1),(2,1),(1,2),(1,3)]:
            c=dict(m=8,k=8,stride=15,router_calibration=True,samples=280,steps=3,wrapper='circular',edge_ps=.5,output_shutter_edge_ps=.5,awgr_db=1.8,awgr_xt_db=-13,pre_depth=t[0],post_depth=t[1],fir_stage_db=.25,fir_style=style,fir_param=4.5 if style=='kaiser' else .2,broad_order=3,broad_width=11.,slope=.032,gain=28.5,trim=.35)
            r=replay(c,9327314,calls=8,streams=1,factory=FIRTile);print(style,t,[(round(x['core_fJ_per_MAC'],3),round(x['ratio_full_field_rms'],3),round(x['min_local_gain_db'],3)) for x in r['stage']])
