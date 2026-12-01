"""Finite-waveform test of a type-II travelling register with group-delay reset cells."""
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
import sys
import math
import numpy as np

from aperture import Coupon, HERE, walks, cold, pump_profile, strength, C_MM_PS
sys.path.insert(0,str(HERE.parent/'modes'))
from ring import Ring, Config, replay
from weak import layout, site_prices

class SectionRing(Ring):
    def __init__(self,c,seed,*,device):
        self.device=device
        super().__init__(c,seed)
        j=device.segments
        self.pump_half=10**(-(device.length_mm/10*device.high_db_cm/j)/40)
        self.pump_cell=10**(-device.reset_high_db/20)
        self.pump_mean=np.mean(pump_profile(device))
        # Phase and residual mismatch are static fabrication stress after trimming.
        eps=device.reset_fraction_error
        self.reset_i=np.exp(2j*np.pi*(self.f-self.mid)*self.iwalk*eps)
        self.reset_p=np.exp(2j*np.pi*(self.f-2*self.mid)*self.pwalk*eps + 1j*device.reset_phase_rad)

    def program(self,w):
        super().program(w)
        for h in self.mask:h/=self.pump_mean
        self.mask_scale/=self.pump_mean
        if self.mask_scale>3.:
            raise ValueError('Weak-program normalized peak coupling above 3; strong-domain inverse unverified')

    def evolve(self,s,i,p):
        j=self.device.segments
        for a in range(j):
            p*=self.pump_half
            s/=j;i/=j;p/=j
            super().evolve(s,i,p)
            s*=j;i*=j;p*=j
            p*=self.pump_half
            if a<j-1:
                p*=self.pump_cell
                if self.device.reset_fraction_error or self.device.reset_phase_rad:
                    i[:]=self.advance(i,self.reset_i)
                    p[:]=self.advance(p,self.reset_p)

def configured(c,d):
    tp,ti=walks(d);act,_=cold(d)
    return replace(c,walk_ps=tp/d.segments,idler_walk_ps=ti/d.segments,
                   active_db=act,slope=strength(d,25.))

def run(c,d,seed,calls=12,streams=1,kind='dense'):
    c=configured(c,d)
    physical=asdict(c)
    # The delay cells occupy an assumed 0.7 mm useful path plus the relative
    # delay, inserted between the j grating pieces. Prices include both muxes
    # and both independent carrier-phase trims at each reset.
    tp,ti=walks(d);links=d.segments-1
    cell_length=max(abs(tp),abs(ti),abs(tp-ti))*C_MM_PS/2.2/d.segments + .7
    effective_length=d.length_mm+links*cell_length
    physical['ppln_mm']=effective_length
    a=layout(physical)
    stages=replay(c,seed,calls,streams,kind,engine=partial(SectionRing,device=d))
    if 'stages' not in stages:return stages
    m=c.modes*c.parallel
    prices=site_prices()
    # layout() has priced effective_length as nonlinear guide. The reset path
    # has coupling and trim sites of its own, with the remaining track at its
    # passive pitch. Only the active poling length has the PPLN site price.
    geometry_correction=m*(d.length_mm-effective_length)/5*prices['ppln']
    geometry_correction+=m*links*(2*(prices['triplexer']+prices['carrier_trim'])+cell_length*c.pitch_mm)
    stages.update(coupon=asdict(d),site_delay_facet_mm2=a['counted_area_mm2']+geometry_correction,
                  phase_reset_stations=m*links,ppln_pieces=m*d.segments,pump_return_contains_site_loss=True)
    return stages
