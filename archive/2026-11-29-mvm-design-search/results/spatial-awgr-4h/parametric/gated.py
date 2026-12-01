"""Output-aperture variants of the fully pumped optical-restoration stage."""
import math
import sys
import numpy as np
from physical import HERE,ObservePort,SerialPump,UnfilteredPump
sys.path.insert(0,str(HERE.parent/'validation'))
from port_audit import Shutter,transfer

class TerminalGate:
    def __init__(self,*args,shutter,**kwargs):
        super().__init__(*args,**kwargs)
        self.sh=shutter;self.trans=transfer(shutter,self.T,self.fs)

    def program(self,W):
        scale=10**((self.sh.insert_db+self.sh.scale_extra_db)/20) if self.sh.active else 1.
        super().program(W*scale)

    def amplify(self,raw,state,rng):
        obs,clean,state,pump,ase=super().amplify(raw,state,rng)
        obs=obs*self.trans;clean=clean*self.trans
        if self.sh.active and self.c.vacuum and self.c.noise:
            v=math.sqrt(self.fs/(4*self.c.bright))*(rng.normal(size=obs.shape)+1j*rng.normal(size=obs.shape))
            obs+=self.advance(v*np.sqrt(1-self.trans**2),self.out_filter)
        return obs,clean,state,pump,ase

class GatedOPA(ObservePort,TerminalGate,UnfilteredPump):
    pass

class GatedSerial(ObservePort,TerminalGate,SerialPump):
    pass
