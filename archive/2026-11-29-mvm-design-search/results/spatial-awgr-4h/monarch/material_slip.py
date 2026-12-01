"""A single physical slow link with lossy, dispersive, tapped material at every visit."""
import numpy as np
from fitted_slip import FittedSlip
from material_tile import MaterialTile,Coupon,ModalCoupon,cold,strength
from material_taper import MaterialTaper


class MaterialSlip(FittedSlip):
    evolve=MaterialTile.evolve
    facet=MaterialTile.facet
    shift=staticmethod(MaterialTile.shift)
    pair_gain=MaterialTile.pair_gain
    quadrature=MaterialTaper.quadrature
    put=MaterialTaper.put
    op=MaterialTaper.op
    finite_fit=MaterialTaper.finite_fit
    loaded_calibration=MaterialTaper.loaded_calibration

    def __init__(self,c,w,device):
        self.die=(ModalCoupon if 'ng_high' in c['coupon'] else Coupon)(**c['coupon']);d=self.die
        self.mux_half=10**(-getattr(d,'native_mux_db',0.)/40)
        self.tap=c.get('material_tap',1.);self.st=self.tap**.5;self.sb=(1-self.tap)**.5;self.bypass=10**(-c.get('bypass_db',.025)/20)
        self.passive_unpumped=self.tap*10**(-cold(d)[0]/20)+(1-self.tap)*self.bypass
        super().__init__({**c,'slope':strength(d,25.),'cg_steps':0,'loaded_epochs':0},w,device)
        MaterialTile.prepare_propagation(self);self.pairs=self.quadrature()
        self.c['cg_steps']=c.get('cg_steps',0);self.c['loaded_epochs']=c.get('loaded_epochs',0)
        if self.c['cg_steps']:self.finite_fit(w)
        self.loaded_calibration(w,device,self.c['loaded_epochs'])

    def linear_slip_inputs(self,q,path):
        fs=self.fs;a=[];level=self.port*np.sqrt(self.gain)*self.guidepass**(self.slot-1)*path
        for t in range(self.slot):
            g=(q-t)%self.m;head=fs-self.slips[t,q];a.append(self.basisin[:,g,head:head+fs].conj()*level)
        return np.stack(a)
