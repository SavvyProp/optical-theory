"""Apply physical, finite MZI splice and a common native-output shutter during calibration and testing."""
import itertools
import json
import sys
from functools import lru_cache
from pathlib import Path
import time

import numpy as np
from scipy.special import ndtr

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'loaded'))
import study


@lru_cache(maxsize=256)
def aperture(samples, order, edge, output_shutter, extinction_db=40., gate_loss=.03):
    t=(np.arange(samples)+.5)*40/samples
    # Positive native spectral phase advance equals physical time delay T - advance.
    delay_bins=(-order)%64
    shift=40*delay_bins/64
    index=delay_bins*samples//64
    if delay_bins*samples%64: raise ValueError('Insufficient grid for exact branch wrap')
    leakage=np.arctan(10**(-extinction_db/20))
    swing=np.pi/2-2*leakage
    def step(x):return ndtr(x*2.563103/edge)
    if order:
        # Arm following each arriving sample that enters the accepted output slot.
        head=t<40-shift
        a=leakage+swing*step(t-(40-shift))
        b=leakage+swing*step(((t+shift)%40)-shift)
        through=np.where(head,np.cos(a)*np.sin(b),np.sin(a)*np.cos(b))*10**(-2*gate_loss/20)
    else: through=np.ones_like(t)
    if output_shutter:
        window=10**(-gate_loss/20)*np.sin(leakage+swing*(step(t)-step(t-40)))
    else: window=np.ones_like(t)
    return through,index,window


def simulate(period,loss,seed,brightness,extra,edge,output_shutter,sl=.032,calls=24,
             facet=300.,up=6,steps=4,db=29.,output_isolation=40.):
    def splice(stage,branch,field,mode):
        order=int(stage.orders[branch,-1])
        trans,index,w=aperture(stage.ns,order,edge,output_shutter)
        stage.reg[branch]=1
        return np.roll(field*trans,index,axis=-1)*w
    if edge:
        study.Stage.branch_window=splice
    elif hasattr(study.Stage,'branch_window'):
        del study.Stage.branch_window
    ans=study.evaluate(4,db,brightness,sl=sl,seed=seed,calls=calls,streams=3,up=up,loss=loss,u=.8,
        iters=8,steps=steps,margin=.10,period=period,spontaneous=1,output_db=1.,
        isolation_db=output_isolation,bleed_phase=.1,compensate=1,return_jitter=.01,reset=24,
        lap_extra_db=extra,facet_isolation_db=facet,facet_drift=.02)
    ans.update(edge_ps=edge,output_shutter=output_shutter,register_extinction_db=40.,reg_gate_insertion_db=.03,
               conditional_in_slot_sampling=True)
    return ans


def main():
    deadline=json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']
    from datetime import datetime
    stop=datetime.fromisoformat(deadline).timestamp()
    sets=[]
    for br,extra in ((130000,0.),(180000,.2),(180000,0.),(130000,.2)):
        for seed,edge in itertools.product((101,36117),(1.5,0.)):
            sets.append((1200.,1.08,seed,br,extra,edge,True))
    for per,loss in ((1088.,.989),(1152.,1.04)):
        for br,extra,seed in itertools.product((130000,180000),(0.,.2),(101,36117)):
            sets.append((per,loss,seed,br,extra,1.5,True))
    for edge,shutter in ((.7,True),(3.,True),(1.5,False)):
        for seed in (101,36117):
            sets.append((1088.,.989,seed,130000,0.,edge,shutter))
    with (HERE/'register_loaded.jsonl').open('w') as fh:
        for point in sets:
            if '--replay' not in sys.argv and time.time()>=stop: break
            ans=simulate(*point)
            fh.write(json.dumps(ans)+'\n');fh.flush()
            print(point,round(ans['pair_rms'],4),[round(v,2) for v in ans['wall_fj_mac']],flush=True)

if __name__=='__main__': main()
