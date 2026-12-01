"""Type-II walkoff, finite PPLN propagation, loss and between-section group reset.

Every nonlinear traversal propagates a finite signal, existing idler, and actual
returned pump on a padded three-period grid. Only the physical one-period gate
enters the next storage loop. Fixed group/carrier delays center each grating.
"""
import sys
from dataclasses import dataclass
import numpy as np
from guard_line import GuardLine
from tile_packet import HERE,propagate
sys.path.insert(0,str(HERE.parent/'material'))
from aperture import Coupon,cold,walks,strength,pump_profile


@dataclass(frozen=True)
class ModalCoupon(Coupon):
    ng_high:float=2.30
    ng_signal:float=2.25
    ng_idler:float=2.25
    native_mux_db:float=0.


class MaterialTile(GuardLine):
    def __init__(self,c,w,device):
        self.die=(ModalCoupon if 'ng_high' in c['coupon'] else Coupon)(**c['coupon'])
        self.mux_half=10**(-getattr(self.die,'native_mux_db',0.)/40)
        self.tap=c.get('material_tap',1.);self.st=self.tap**.5;self.sb=(1.-self.tap)**.5
        self.bypass=10**(-c.get('bypass_db',.025)/20)
        cc={**c,'slope':strength(self.die,25.),'router_calibration':True}
        super().__init__(cc,w,device)
        self.prepare_propagation()

    def prepare_propagation(self):
        cc=self.c;d=self.die;v=self.c['slices'];seg=d.segments;fs=self.fs
        self.material_f=np.fft.fftfreq(3*fs)*fs
        delay_p,delay_i=walks(d);unit=self.c['pitch']/1000/seg
        self.i_center=(self.k-1)/2;self.p_center=self.c.get('pump_center_bins',(self.fmax+self.k-1)/2)
        self.fi=np.exp(-1j*np.pi*(self.material_f-self.i_center)*delay_i*unit/v)
        self.fp=np.exp(-1j*np.pi*(self.material_f-self.p_center)*delay_p*unit/v)
        self.rx_i=np.exp(-2j*np.pi*(self.material_f-self.i_center)*delay_i*unit*d.reset_fraction_error)
        self.rx_p=np.exp(-2j*np.pi*(self.material_f-self.p_center)*delay_p*unit*d.reset_fraction_error+1j*d.reset_phase_rad)
        self.sh=10**(-d.length_mm/10*d.native_db_cm/seg/v/40)
        self.ph=10**(-d.length_mm/10*d.high_db_cm/seg/v/40)
        self.rc=10**(-d.reset_native_db/20);self.rp=10**(-d.reset_high_db/20)
        self.spill=[]
        self.iso_amp=10**(-cc.get('isolation_db',100.)/20)
        self.iso_phase=self.rngdev.uniform(0,2*np.pi,(self.m,1))
        self.idlcar=np.exp(2j*np.pi*self.offsets[:,None]*np.arange(3*fs)/fs)

    def pair_gain(self,fr,r):
        d=self.die;tp,ti=walks(d);j=d.segments
        u=((fr-self.fmax/2)*tp+(r-(self.k-1)/2)*(tp-ti))*self.c['pitch']/1000/j
        rounds=np.arange(j);profile=pump_profile(d)
        h=np.sinc(u)*np.mean(profile*np.exp(1j*(-2*np.pi*u[:,None]*d.reset_fraction_error+d.reset_phase_rad)*rounds),axis=1)
        active=10**(-cold(d)[0]/20)
        return h*self.tap*active*(self.tap*active+(1.-self.tap)*self.bypass)**(self.slot-1)

    @staticmethod
    def shift(x,phase):
        return np.fft.ifft(np.fft.fft(x,axis=-1)*phase,axis=-1)

    def facet(self,s,i,phase):
        b=self.iso_amp*np.exp(1j*(phase+self.iso_phase));a=np.sqrt(1-self.iso_amp**2)
        return a*s-b.conj()*self.idlcar*i,b*self.idlcar.conj()*s+a*i

    def evolve(self,signal,idler,pump):
        c=self.c;d=self.die;fs=self.fs;v=c['slices'];j=d.segments;steps=max(1,c['steps']//v)
        sl=slice(fs,2*fs)
        streams=len(signal)
        z=np.zeros((3,streams,self.m,3*fs),complex)
        z[0,:,:,sl]=self.st*self.mux_half*signal;z[1,:,:,sl]=self.st*self.mux_half*idler;z[2,:,:,sl]=pump
        s,i,p=z
        if c.get('isolation_db',100.)<90:s,i=self.facet(s,i,0.)
        for a in range(j):
            i=self.shift(i,self.fi**(-v));p=self.shift(p,self.fp**(-v))
            for k in range(v):
                i=np.ascontiguousarray(self.shift(i,self.fi)*self.sh/(j*v));p=np.ascontiguousarray(self.shift(p,self.fp)*self.ph/(j*v));s=np.ascontiguousarray(s*self.sh/(j*v))
                propagate(s.size,s,i,p,steps)
                s*=j*v*self.sh;i=self.shift(i,self.fi)*(j*v*self.sh);p=self.shift(p,self.fp)*(j*v*self.ph)
            i=self.shift(i,self.fi**(-v));p=self.shift(p,self.fp**(-v))
            if a+1<j:
                s*=self.rc;i=self.shift(i,self.rx_i)*self.rc;p=self.shift(p,self.rx_p)*self.rp
        if c.get('isolation_db',100.)<90:s,i=self.facet(s,i,np.pi+c.get('facet_offset',.12))
        signal[:]=self.st*self.mux_half*s[:,:,sl]+self.sb**2*self.bypass*signal
        idler[:]=self.st*self.mux_half*i[:,:,sl]+self.sb**2*self.bypass*idler
        pump[:]=p[:,:,sl]
        norm=np.sum(abs(i)**2)
        self.spill.append(float(1.-np.sum(abs(i[:,:,sl])**2)/max(1e-30,norm)))
