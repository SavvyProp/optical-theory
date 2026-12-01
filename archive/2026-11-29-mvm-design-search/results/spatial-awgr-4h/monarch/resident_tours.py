"""Common pump ring across several complete data tours within one MVM.

A stationary site's P-slot pump program returns after exactly P data visits.
All active tours share its actual returned optical fields. Between independent
vectors the pump executes a charged blank tour while the data ports clear.
There is one physical stored mask for each (group, site), even for fresh W.
"""
import numpy as np
from loaded_fit import LoadedTaper
from material_taper import MaterialTaper


class Resident:
    def folded_masks(self):
        P=self.slot//self.tours
        a=np.asarray(self.pumps).reshape(self.tours,P,self.m,self.fs);self.form_difference=float(np.linalg.norm(a-a.mean(axis=0))/max(1e-30,np.linalg.norm(a)))
        common=a.mean(axis=0);self.pumps=list(np.tile(common,(self.tours,1,1)))

    def flow(self,raw,ret,mean,rng,training=False):
        c=self.c;m=self.m;F=self.fs;v=len(raw);P=self.slot//self.tours
        if self.d!=1:raise ValueError('Tour-resident experiment uses a one-shot local group')
        sig=self.input(raw);idl=np.zeros_like(sig);cost=inc=left=0.;returns=[]
        if c.get('model_clear',False) and hasattr(self,'last_clear') and not training:
            leak=10**(-c['reset_db']/20);sig+=leak*self.last_clear[0];idl+=leak*self.last_clear[1]
        cold=ret is None;drive_trans=np.sqrt(1-c['coupler']**2);alpha=self.refamp
        # If a previous independent vector used these stored weights, the pump
        # traverses a whole unloaded tour during the data/idler reset gap.
        idle=[]
        if not training and not cold:
            for a in range(P):
                mask=self.pumps[a];drive=mask-alpha*mean[-P+a];pp=drive+alpha*ret[-P+a]*np.exp(1j*rng.normal(0,c['return_phase'],(v,m,1)))
                cost+=np.sum(abs(drive/drive_trans)**2)/F
                ss=np.zeros_like(pp);ii=np.zeros_like(pp);pp=np.ascontiguousarray(pp);self.evolve(ss,ii,pp);idle.append(pp)
        for idx in range(self.slot):
            mask=self.pumps[idx];ref=idx-P
            if training or (idx<P and cold):
                pp=np.broadcast_to(mask,(v,m,F)).copy();drive=mask
            else:
                if idx<P:
                    prior=idle[idx];ideal=self.pumps[idx]
                    if hasattr(self,'die'):
                        from material_tile import cold as insertion
                        ideal=ideal*10**(-insertion(self.die)[1]/20)
                else:prior=returns[ref];ideal=mean[ref]
                drive=mask-alpha*ideal
                pp=drive+alpha*prior*np.exp(1j*rng.normal(0,c['return_phase'],(v,m,1)))
            cost+=np.sum(abs(drive/drive_trans)**2)/F
            pp=np.ascontiguousarray(pp);sig=np.ascontiguousarray(sig);idl=np.ascontiguousarray(idl);inc+=np.sum(abs(pp)**2)
            self.evolve(sig,idl,pp);left+=np.sum(abs(pp)**2);returns.append(pp.mean(axis=0) if training else pp)
            if idx+1<self.slot:
                sig*=self.guidepass*np.exp(1j*rng.normal(0,0 if training else c['lap_phase'],(v,m,1)))
                idl*=self.guidepass*np.exp(1j*rng.normal(0,0 if training else c['lap_phase'],(v,m,1)))
            sig=np.roll(sig,1,axis=1)
        if c.get('model_clear',False) and not training:self.last_clear=(sig.copy(),idl.copy())
        return idl*(self.port/self.norm),returns,dict(pump_pJ=float(cost/(self.slope*.25)),depletion=float(1-left/max(1e-30,inc)))


class ResidentTaper(Resident,LoadedTaper):
    def __init__(self,c,w,device):
        super().__init__(c,w,device);self.folded_masks()


class ResidentMaterial(Resident,MaterialTaper):
    def __init__(self,c,w,device):
        super().__init__(c,w,device);self.folded_masks()
