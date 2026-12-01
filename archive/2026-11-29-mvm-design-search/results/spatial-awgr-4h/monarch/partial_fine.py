"""Independent small AWGRs transpose only the local radix digital coordinate."""
import numpy as np
from router import Router,phase_sigma


class PartialFine:
    def __init__(self,m,r,c,rng):
        if m%r or r>8:raise ValueError('Physical partial-sorter banks must partition the input modes')
        self.m=m;self.r=r;self.path_db=c['awgr_db'] if r>1 else 0.;self.aperture=(r-1)/r
        self.modules=[r]*(m//r) if r>1 else [];self.copies=2 if r>1 else 1
        self.nodes=[]
        for q in range(m//r):
            if r==1:break
            e=rng.normal(0,phase_sigma(r,c['awgr_xt_db']),r);e-=e.mean()
            h=rng.normal(0,c['spatial_jitter_fs']*c['pitch']*1e-6,r)
            self.nodes.append(Router(r,1,c['awgr_db'],tuple(e),tuple(h)))

    def transfer(self,f):
        fs=len(f);m,r=self.m,self.r
        if r==1:return np.broadcast_to(np.eye(m,dtype=complex)[:,:,None],(m,m,fs))
        z=np.zeros((m,m,fs),complex)
        for p,node in enumerate(self.nodes):
            bank=slice(p*r,(p+1)*r);z[bank,bank]=node.transfer(f)
        return z
