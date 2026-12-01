"""Two passive native-band leakage ports on the inter-array weight-transfer line."""
import math

import numpy as np

from replay import half_vacuum


class NativeLeakage:
    def __init__(self, first, second, settings, seed, independent):
        self.first,self.second=first,second
        ratio=10**(-settings["native_selector_er_db"]/10)
        self.take=math.sqrt(ratio/(1+ratio))
        self.keep=1/math.sqrt(1+ratio)
        self.transfer=10**(-settings.get("native_interguide_db",0.)/20)
        self.unused=math.sqrt(1-self.transfer**2)
        self.rng=np.random.default_rng(seed+431729)
        phase=self.rng.uniform(-np.pi,np.pi,(2,first.sites,1))
        self.phases=(np.ones_like(phase) if settings.get("native_phases_aligned",False)
                     else np.exp(1j*phase))
        self.independent=independent
        self.fields=[]
        self.visit=0
        if not settings.get("charge_selector_loss_extra",False):
            # Both layouts already contain native-band high/low selectors.
            # Move this measured portion of each lap's attenuation to those
            # physical ports, where its leaked field can now reach the other lane.
            for sim in (first,second):
                for attr in ("ds","di","last_ds","last_di"):
                    remaining=getattr(sim,attr)/self.keep
                    if remaining>1+1e-12:
                        raise ValueError("Selector passband loss exceeds the modeled passive native route.")
                    setattr(sim,attr,remaining)

    def vacuum(self,sim,shape):
        return sim.norm*half_vacuum(self.rng,shape,sim.FS,sim.bright)

    def start(self):
        self.fields=[]
        self.visit=0

    def give(self,signal,partial):
        """High-band drop after DFG A. Propagate its correlated unused-port vacuum."""
        tap=[]
        for field in (signal,partial):
            dark=0. if self.first._training else self.vacuum(self.first,field.shape)
            if not self.independent:
                tap.append(self.take*field-self.keep*dark)
            field[:]=self.keep*field+self.take*dark
        if not self.independent:
            self.fields.append(tap)

    def accept(self,signal,partial):
        """High-band add before DFG B. Trace out its unused native output."""
        for arm,field in enumerate((signal,partial)):
            if self.independent:
                injected=0. if self.second._training else self.vacuum(self.second,field.shape)
            else:
                tapped=self.fields[self.visit][arm]*(self.second.norm/self.first.norm)
                injected=self.transfer*self.phases[arm]*tapped
                if not self.second._training and self.unused:
                    injected+=self.unused*self.vacuum(self.second,field.shape)
            field[:]=self.keep*field+self.take*injected
        self.visit+=1

    def finish(self):
        if not self.independent and self.visit!=len(self.fields):
            raise ValueError("The two arrays executed different numbers of DFG visits.")
        self.fields=[]
