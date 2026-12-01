"""Ideal-field and Manley-Rowe checks of the two restoration encodings and extra visits."""
from dataclasses import replace
import json
import numpy as np
from restorer import HERE,Config
from folded import Fold,GainRing

def main():
    rng=np.random.default_rng(436019);out=[]
    for scheme in ('phase-preserving','real-quadrature'):
        for visits in (1,2,4,8):
            c=Config(modes=2,teeth=16,parallel=2,code='flat',noise=False,vacuum=False,
                     gain_db=14.,trim_db=0.,terminal_pad=250.,samples_per_tooth=12,min_samples=192)
            o=Fold(scheme=scheme,length_mm=4.,visits=visits,native_return_db=0.,low_db_cm=0.,
                    high_db_cm=0.,input_db=0.,output_db=0.,walk_ps_mm=0.,guard_ps=85.,output_lap_ps=250.,
                    gdd_low_ps2_per_mm=0.,gdd_high_ps2_per_mm=0.,slices=3,steps_per_slice=24,
                    reference_phase_rad=0.,native_lap_phase_rad=0.,coupling=0.,store='frames')
            s=GainRing(c,267,opa=o);x=rng.normal(size=(1,s.n))*1e-8;pre=s.encode(x)
            y=s.pass_train(pre,rng,False)[0]
            err=np.linalg.norm(s.decode(y)-x*10**(c.gain_db/20))/np.linalg.norm(x*10**(c.gain_db/20))
            raw=s.encode(rng.normal(size=(1,s.n))*.3)
            low=s.launch_low(raw,rng,False);incident=np.ones((1,s.m))
            a,p,t=s.in_guide(low,incident,rng,False)
            e1=np.mean(np.sum(abs(low)**2,axis=-1)/s.fs)+2*s.winenergy
            e2=np.mean(np.sum(abs(a)**2,axis=-1)/s.fs)+2*t
            out.append(dict(scheme=scheme,visits=visits,small_signal_field_rel=err,relative_energy_residual=abs(e1-e2)/e1))
    if max(q['small_signal_field_rel'] for q in out)>1e-6 or max(q['relative_energy_residual'] for q in out)>1e-7:
        raise ValueError(out)
    (HERE/'ideal-limits.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
