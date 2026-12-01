"""Scalar four-guide native DFG with phase advances applied on the input bus.

One spatial data mode and one collected idler per guide. Use the existing
depleted per-guide propagation kernel, identical fixed matrices, windows,
brightness, pump UE and SOA, with a full two-period splitter-normalized copy.
Input crop, optical splice, mesh rephasing, trunk propagation loss and output
filter are explicit. An unselected external bus may leak to other time slots;
a separate interleaved test can bound its contribution.
"""
import copy
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'results/native-dfg-15min/compiler'))
from handoff import simulate
from study import Stage, N


def duplicated_crop(field,h,up,b,edge=1.5):
    ns=field.shape[1]
    tau=40/ns
    times=(np.arange(2*ns)+.5)*tau
    lo=np.arctan(.01)
    swing=np.pi/2-2*lo
    psi=lo+swing*ndtr((times-40)*2.563103/edge)
    dlen=40*.299792458/2.2
    longtrans=10**(-.03*dlen/10/20)
    wave=np.concatenate((field*np.cos(psi[:ns]),longtrans*field*np.sin(psi[ns:])),axis=1)
    # Per-period amplitude. Same conservative 0.3 dB source optics allowance
    # as the guard study. Only the additional unequal path lengths are explicit.
    trunk=(30-10*b)*.299792458/2.2
    wave*=10**(-(.3+.03*trunk/10)/20)/math.sqrt(2)
    idx=b*ns//4
    n=ns+h*up
    t=(np.arange(n)+.5)*tau
    alpha=lo+swing*(ndtr(t*2.563103/edge)-ndtr((t-n*tau)*2.563103/edge))
    # The original Stage entrance already includes one on-state gate insertion.
    return wave[:,idx:idx+n]*np.sin(alpha)/np.cos(lo)


class StaticInput(Stage):
    fits=[]
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.fits.append(self.fit)

    def set_program(self,w):
        super().set_program(w)
        for b in range(self.B):
            offset=b*self.ns//self.B
            shifted=np.roll(self.fields[b,:,:self.ns],-offset,axis=1)*math.sqrt(2)
            self.fields[b]=np.concatenate((shifted,shifted[:,:self.ext]),axis=1)

    def flow(self,x,mode,rng=None):
        self.wave=np.zeros((len(x),self.ns),complex)
        y=np.zeros((len(x),N),complex)
        self.cold=self.lastcost=self.depletion=0.
        for b in range(self.B):
            # Run one scalar branch of the same validated native solver. Its
            # internal idler is rotated by exp(-i*.53*b) so the fixed facet
            # mixing, pump, external feedthrough and output use the identical
            # physical phase conventions as the original four-branch kernel.
            branch=copy.copy(self)
            branch.B=1
            phase=np.exp(1j*.53*b)
            branch.fields=self.fields[b:b+1]/phase
            branch.reg=np.ones((1,N),complex)
            branch.bleed=self.bleed/phase
            branch.store={(0,t):self.store[(b,t)] for t in range(self.H) if (b,t) in self.store}
            branch.mean={(0,t):self.mean[(b,t)] for t in range(self.H) if (b,t) in self.mean}
            def record(ib,window,kind):
                self.wave+=window*phase*branch.amp/(np.sqrt(self.B)*branch.norm)
                return window
            branch.branch_window=record
            def guard(field,h,up,edge,jitter,loss):
                return duplicated_crop(field,h,up,b,edge)
            with patch('study.tap_guard',guard):
                y+=phase*Stage.flow(branch,x/np.sqrt(self.B),mode,rng)/np.sqrt(self.B)
            self.cold+=branch.cold
            self.lastcost+=branch.lastcost
            self.depletion+=branch.depletion/self.B
            for (_,t),value in branch.store.items():self.store[(b,t)]=value
            for (_,t),value in branch.mean.items():self.mean[(b,t)]=value
        return y


if __name__=='__main__':
    db=.2-(.03-10*math.log10(1-1e-4)-.012)
    with (HERE/'static_input.jsonl').open('w') as f, patch('handoff.OpticalStage',StaticInput):
        for gain,trim in ((29.,(.26,.29)),(28.5,(.34,.61))):
            for seed in (101,36117,9026,9283):
                StaticInput.fits=[]
                r=simulate(seed,4.,False,calls=96,margin=trim,gain_db=gain,lap_extra=db)
                r['basis_fit']=StaticInput.fits
                f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
