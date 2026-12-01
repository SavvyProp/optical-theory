"""Conservative coherent packet spill after the physical native shutter on loaded guide fields."""
import json,math
import numpy as np
from scipy.special import ndtr
from registers import aperture,study,HERE


def evaluate(seed, period,loss,extra,edge=1.5):
    stats=np.zeros(3)
    def register(stage,b,data,mode):
        order=int(stage.orders[b,-1]);trans,d,w=aperture(stage.ns,order,edge,True)
        stage.reg[b]=1
        wanted=np.roll(data*trans,d,axis=-1)*w
        if mode!='load':return wanted
        if b==0:
            stage.wanted=np.zeros_like(wanted)
            stage.pre_abs=np.zeros_like(wanted.real);stage.post_abs=np.zeros_like(wanted.real)
        stage.wanted+=wanted
        if order:
            # Conservative: the second MZI routes all wrong-arm power to the output.
            # Sum branch amplitudes in absolute value before squaring (unknown wrong-arm phase).
            t=(np.arange(stage.ns)+.5)*40/stage.ns
            shift=40*d/stage.ns
            leak=np.arctan(.01);sw=np.pi/2-2*leak
            def rise(x):return ndtr(x*2.563103/edge)
            def shutter(x):return 10**(-.03/20)*np.sin(leak+sw*(rise(x)-rise(x-40)))
            a=leak+sw*rise(t-(40-shift))
            head=t<40-shift
            pre=np.roll(abs(data)*(head*np.sin(a)),d,axis=-1)*shutter(t-40)
            post=np.roll(abs(data)*((~head)*np.cos(a)),d,axis=-1)*shutter(t+40)
            stage.pre_abs+=pre;stage.post_abs+=post
        if b==stage.B-1:
            stats[:]+=[np.sum(abs(stage.wanted)**2),np.sum(stage.pre_abs**2),np.sum(stage.post_abs**2)]
        return wanted
    study.Stage.branch_window=register
    s=study.evaluate(4,29.,180000,sl=.032,seed=seed,calls=24,streams=3,up=8,loss=loss,u=.8,
        iters=8,steps=4,margin=.1,period=period,spontaneous=1,output_db=1.,isolation_db=40.,
        bleed_phase=.1,return_jitter=.01,reset=24,lap_extra_db=extra)
    s.update(edge_ps=edge,pre_wrong_energy_bound_over_wanted=stats[1]/stats[0],
        post_wrong_energy_bound_over_wanted=stats[2]/stats[0],
        combined_spill_bound_over_wanted=sum(stats[1:])/stats[0])
    return s

if __name__=='__main__':
    with (HERE/'spill.jsonl').open('w') as fh:
        for period,loss in [(1088.,.989),(1200.,1.08)]:
            for seed in (101,36117):
                a=evaluate(seed,period,loss,.2)
                fh.write(json.dumps(a)+'\n');fh.flush()
                print(seed,period,a['combined_spill_bound_over_wanted'],flush=True)
