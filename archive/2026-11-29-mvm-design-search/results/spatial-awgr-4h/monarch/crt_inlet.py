"""Strict physical-radix product routers for a cyclic interleaver.

For coprime factors M=a b, CRT wiring labels every port by (p mod a,p
mod b). A bank of b devices of radix a shifts the first digit by f mod a,
then a devices of radix b shift the second by f mod b. Both digits of
(p+f) mod M are recovered. Each physical device may have independent errors.
"""
from math import ceil,gcd
import numpy as np
from router import Router, apply_packet, phase_sigma


def factors(m):
    if 2<=m<=8:return (m,)
    choices=[(a,m//a) for a in range(2,9) if m%a==0 and 2<=m//a<=8 and gcd(a,m//a)==1]
    if not choices:raise ValueError('No implemented <=8 physical CRT factorization for this width')
    return min(choices,key=lambda rs: (sum(rs),max(rs),rs))


class SmallFabric:
    def __init__(self,m,config,rng):
        self.m=m;self.rs=factors(m);self.path_db=len(self.rs)*config['awgr_db']
        self.aperture=sum(1-1/r for r in self.rs)
        self.copies=1+ceil(self.aperture)
        self.stages=[]; self.modules=[]
        # stage indexes are physical rail numbers in the increasing local digit order.
        for r in self.rs:
            other=m//r
            groups=[]
            for g in range(other):
                ix=np.array(sorted((p for p in range(m) if p%other==g),key=lambda p:p%r))
                e=rng.normal(0,phase_sigma(r,config['awgr_xt_db']),r);e-=e.mean()
                delay=rng.normal(0,config['spatial_jitter_fs']*config['pitch']*1e-6,r)
                router=Router(r,1,config['awgr_db'],tuple(e),tuple(delay))
                groups.append((ix,router));self.modules.append(r)
            self.stages.append(groups)

    def transfer(self,f):
        f=np.atleast_1d(f)
        ht=np.tile(np.eye(self.m,dtype=complex)[:,:,None],(1,1,len(f)))
        for groups in self.stages:
            buf=np.zeros_like(ht)
            for ix,r in groups:buf[ix]=np.einsum('oif,ikf->okf',r.transfer(f),ht[ix])
            ht=buf
        return ht

    def flow(self,raw,mode,edge,pitch):
        v,m,fs=raw.shape
        if mode=='circular':
            for groups in self.stages:
                y=np.zeros_like(raw)
                for ix,r in groups:
                    for j in range(v):
                        y[j,ix]=apply_packet(raw[j,ix],r,wrapper='circular',edge_ps=edge,pitch_ghz=pitch)
                raw=y
            return raw,0
        factor=self.copies if mode=='duplicate' else 1
        periods=2+self.copies+factor
        x=np.zeros((v,m,periods*fs),complex)
        for j in range(factor):x[:,:,fs*(j+1):fs*(j+2)]=raw/np.sqrt(factor)
        f=np.fft.fftfreq(periods*fs)*fs
        z=np.fft.fft(x,axis=-1)
        for groups in self.stages:
            b=np.zeros_like(z)
            for ix,r in groups:b[:,ix]=np.einsum('oif,vif->vof',r.transfer(f),z[:,ix])
            z=b
        wave=np.fft.ifft(z,axis=-1)
        offset=(factor-1)*fs if mode=='duplicate' else round(self.aperture*fs/2)
        return wave[:,:,fs+offset:2*fs+offset],offset/fs
