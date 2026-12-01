"""Replay the archived four-guide implementation with matched pump-return/workload conditions."""
import json,math,sys,subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
kernel=ROOT/'results/native-dfg-15min/loaded/threewave.c'
library=Path('/tmp/native-dfg-threewave.so')
if not library.exists() or library.stat().st_mtime<kernel.stat().st_mtime:
    subprocess.run(['cc','-O3','-shared','-fPIC',str(kernel),'-o',str(library),'-lm'],check=True)
sys.path.insert(0,str(ROOT/'results/native-dfg-layout/topology'))
from static_input import StaticInput,simulate
import handoff

def panel(loss,u,slope,seed,bright=180000,gain_db=29.):
    instances=[]
    class Priced(StaticInput):
        def __init__(self,*args,**kw):
            aa=list(args);aa[3]=bright;aa[4]=slope;aa[7]=loss;aa[8]=u
            self.actual=[];super().__init__(*aa,**kw);instances.append(self)
        def flow(self,x,mode,rng=None):
            y=super().flow(x,mode,rng)
            if mode=='load' and rng is not None:self.actual.append((self.lastcost,self.cold))
            return y
    lap=.2-(.03-10*math.log10(1-1e-4)-.012)
    with patch('handoff.OpticalStage',Priced):
        r=simulate(seed,4.,False,calls=96,margin=(.42,.60),gain_db=gain_db,lap_extra=lap)
    r.update(loss_db=loss,coupler=u,slope=slope,bright=bright,pump_rails_pj_per_vector=[float(np.mean(s.actual,axis=0)[0]) for s in instances])
    return r

if __name__=='__main__':
    with (HERE/'baseline-repriced.jsonl').open('w',buffering=1) as fp:
        for seed in (9026,36117):
            for loss,u,slope in ((1.08,.8,.032),(6.,.48,.032),(3.,.65,.032),(1.08,0.,.032),(1.08,.8,.008)):
                r=panel(loss,u,slope,seed);fp.write(json.dumps(r,allow_nan=False)+'\n')
