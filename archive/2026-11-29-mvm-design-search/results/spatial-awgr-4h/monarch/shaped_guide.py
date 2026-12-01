"""Loaded DFG with a passive domain-shaped QPM envelope in a single uninterrupted guide."""
import numpy as np
from tile_packet import propagate
from material_tile import walks,cold
from material_taper import MaterialTaper


class ShapedGuide(MaterialTaper):
    def __init__(self,c,w,device):
        self.profile=np.asarray(c['qpm_profile'],float)
        if c['coupon']['segments']!=1 or np.max(abs(self.profile))>1.0000001:raise ValueError('Use one physically bounded first-order QPM grating')
        super().__init__({**c,'slices':len(self.profile)},w,device)

    def pair_gain(self,fr,r):
        d=self.die;tp,ti=walks(d);n=len(self.profile);delta=((fr-self.fmax/2)*tp+(r-(self.k-1)/2)*(tp-ti))*self.c['pitch']/1000
        z=(np.arange(n)+.5)/n-.5
        a=np.mean(self.profile*10**(-d.length_mm/10*d.high_db_cm*(z+.5)/20)*np.exp(-2j*np.pi*delta[:,None]*z),axis=1)*np.sinc(delta/n)
        active=10**(-cold(d)[0]/20);return a*self.tap*active*(self.tap*active+(1-self.tap)*self.bypass)**(self.slot-1)

    def quadrature(self):
        points=super().quadrature()
        if len(points)!=len(self.profile):raise ValueError('Degenerate quadrature must be separately combined')
        return tuple((p,i,a*self.profile[j]) for j,(p,i,a) in enumerate(points))

    def evolve(self,signal,idler,pump):
        c=self.c;fs=self.fs;n=len(self.profile);sl=slice(fs,2*fs);v=len(signal);z=np.zeros((3,v,self.m,3*fs),complex)
        z[0,:,:,sl]=self.st*self.mux_half*signal;z[1,:,:,sl]=self.st*self.mux_half*idler;z[2,:,:,sl]=pump;s,i,p=z
        if c.get('isolation_db',100.)<90:s,i=self.facet(s,i,0.)
        i=self.shift(i,self.fi**(-n));p=self.shift(p,self.fp**(-n))
        for g in self.profile:
            s=s*self.sh;i=self.shift(i,self.fi)*self.sh;p=self.shift(p,self.fp)*self.ph
            if abs(g)>1e-12:
                dt=abs(g)/n;phase=np.sign(g)
                s=np.ascontiguousarray(s*dt);i=np.ascontiguousarray(i*dt);p=np.ascontiguousarray(p*(dt*phase))
                propagate(s.size,s,i,p,max(1,c.get('cell_steps',1)))
                s/=dt;i/=dt;p/=(dt*phase)
            s*=self.sh;i=self.shift(i,self.fi)*self.sh;p=self.shift(p,self.fp)*self.ph
        i=self.shift(i,self.fi**(-n));p=self.shift(p,self.fp**(-n))
        if c.get('isolation_db',100.)<90:s,i=self.facet(s,i,np.pi+c.get('facet_offset',.12))
        signal[:]=self.st*self.mux_half*s[:,:,sl]+self.sb**2*self.bypass*signal
        idler[:]=self.st*self.mux_half*i[:,:,sl]+self.sb**2*self.bypass*idler;pump[:]=p[:,:,sl]
