"""Two physical optical switches implement a cyclic rotation of a finite packet.

The first switch routes the final d of a packet to a path one full comb period
shorter. The output switch reunites it with the early part within the next
slot. Outside the ideal native gate the actual field is retained on the 3T grid.
"""
import math
import numpy as np

class Rotation:
    def __init__(self,fs,T,d,edge,extinction):
        self.fs=fs;self.d=int(round(d*fs))%fs;self.dt=self.d/fs
        t=np.arange(3*fs)/fs-1;edge=edge/T
        def win(a,b):
            if not edge:return ((t>=a)&(t<b)).astype(float)
            left=np.clip((t-a)/edge+.5,0,1);right=np.clip((b-t)/edge+.5,0,1)
            return np.minimum(left,right)
        floor=math.asin(10**(-extinction/20))
        def arms(w):
            theta=floor+(.5*math.pi-2*floor)*w
            return np.cos(theta),np.sin(theta)
        self.il,self.ish=arms(win(1-self.dt,1.));self.ol,self.osh=arms(win(0.,self.dt))
    @staticmethod
    def roll(a,n):
        if n==0:return a
        o=np.zeros_like(a)
        if n>0:o[...,n:]=a[...,:-n]
        else:o[...,:n]=a[...,-n:]
        return o
    def apply(self,x,v=0.,phase=1.):
        if not self.d:return x
        lo=self.il*x+self.ish*v;short=self.ish*x-self.il*v
        return self.ol*self.roll(lo,self.d)+self.osh*phase*self.roll(short,self.d-self.fs)

class RotorBank:
    def __init__(self,r):
        c=r.c;k=r.k;m=r.m;p=r.p;self.r=r
        if r.bus_s or c.paired_return or r.travel or r.serp or c.signal_gdd_ps2 or c.idler_gdd_ps2:
            raise ValueError('This rotor realization requires private signal rails and ordinary block exchange')
        if c.guard_fit:raise ValueError('The input rotor carries a single native packet; disable two-copy guard compensation')
        n=c.rotor_step or (k//2-1 if k>=4 else 1)
        if not 0<n<k or math.gcd(n,r.inner)!=1:raise ValueError('Rotor order must generate every phase residue within a block')
        self.step=n
        self.initial=[Rotation(r.fs,r.T,a/p,c.rotor_edge_ps,c.rotor_extinction_db) for a in range(p)]
        self.unit=Rotation(r.fs,r.T,n/k,c.rotor_edge_ps,c.rotor_extinction_db)
        t=np.arange(r.V);order=(t[:,None]*n+np.arange(p)*r.inner)%k
        r.orders=order;r.site_orders=np.broadcast_to(order[:,None,:],(r.V,m,p)).copy()
        r.shifts=np.rint(order*r.fs/k).astype(int);r.site_shifts=np.broadcast_to(r.shifts[:,None,:],(r.V,m,p)).copy()
        r.guard_norm=10**(-c.rotor_pair_db/20) if p>1 else 1.
        r.ds*=10**(-c.rotor_pair_db/20)
    def input(self,field,rng,training):
        r=self.r;c=r.c;captured=field*r.capture if c.read_gate_ps else field.copy()
        if not c.read_gate_ps:captured[...,:r.fs]=0.;captured[...,2*r.fs:]=0.
        x=captured*r.norm*r.port*r.guard_norm/math.sqrt(r.p)
        return np.stack([rotation.apply(x) for rotation in self.initial],axis=2)
    def shift(self,s,vac,rng,training):
        c=self.r.c;v=vac() if c.vacuum and not training else 0.
        phase=np.exp(1j*rng.normal(0,c.rotor_arm_jitter,s.shape[:-1]+(1,))) if c.rotor_arm_jitter and not training else 1.
        return self.unit.apply(s,v,phase)
