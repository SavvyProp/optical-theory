"""Held-optics stress on input amplitude and full-rank correlated-row matrices."""
import json
import math
from pathlib import Path

import numpy as np

from matched import cfg
from study import N, Stage, calibration_gain, energy, fieldgain


def run(profile, seed):
    opt=cfg(seed)
    rg=np.random.default_rng(np.random.SeedSequence([seed,N]))
    ws=rg.normal(size=(2,N,N))
    if profile=='correlated':
        # Both matrices are dense and almost surely full rank. The common positive
        # direction is stronger, so the second native stage sees atypical loading.
        ws=.6+np.sqrt(1-.6**2)*ws
    elif profile=='orthogonal':
        ws=np.stack([np.linalg.qr(w)[0] for w in ws])
    ws/=np.linalg.norm(ws,axis=-1,keepdims=True)
    stages=[]
    gains=[]
    amp_factories=[]
    training=np.random.default_rng(seed+722)
    for w in ws:
        s=Stage(w,4,29.,180000,.032,1200,6,1.08,.80,8,4,
            output_db=1.,isolation_db=40.,bleed_phase=.10,return_jitter=.01,
            lap_extra_db=.2,facet_isolation_db=40.,facet_drift=.03)
        s.flow(training.uniform(-math.sqrt(3),math.sqrt(3),(10,N)),'train')
        val=training.uniform(-math.sqrt(3),math.sqrt(3),(4,3,N))
        pre=np.array([s.flow(v,'load') for v in val]);s.store.clear()
        bias,_,make=calibration_gain(N,s.gain,s.br,30.,30.,.35,3.01,pre,val@w.T,.03)
        stages.append(s);gains.append(bias+.16);amp_factories.append(make)
    x0=rg.uniform(-math.sqrt(3),math.sqrt(3),(24,3,N))
    rows=[]
    for scale in (1.,.5,.25,.1):
        nr=np.random.default_rng(seed+459);vs=np.random.default_rng(seed+9811)
        amps=[factory(g) for factory,g in zip(amp_factories,gains)]
        for s in stages:s.store.clear()
        errors=[];targets=[];cost=[[],[]];gain=[[],[]]
        for xx in x0:
            x=xx*scale
            z=x
            t=x@ws[0].T@ws[1].T
            for i,(s,amp) in enumerate(zip(stages,amps)):
                want=z.conj()@ws[i].T
                pre=s.flow(z,'load',vs)
                clean,z,wall,_,_=amp.step(pre,nr)
                gain[i].extend(fieldgain(clean,want))
                cost[i].append((s.lastcost+wall)*1000/N**2)
            errors.append(energy(z-t));targets.append(energy(t))
        rows.append(dict(input_amplitude=scale,pair_rms=float(np.sqrt(sum(errors)/sum(targets))),
            min_projected_gain_db=[float(min(v)) for v in gain],
            core_fj_mac=[float(np.mean(v)) for v in cost],
            rms_target_relative_to_native_unit=float(np.sqrt(sum(targets)/x0.size))))
    return dict(seed=seed,profile=profile,rank=[int(np.linalg.matrix_rank(w)) for w in ws],
                operator_norm=[float(np.linalg.norm(w,2)) for w in ws],
                fits=[s.fit for s in stages], probes=rows)


if __name__=='__main__':
    with Path(__file__).with_name('operating_range.jsonl').open('w') as f:
        for profile in ('dense','orthogonal','correlated'):
            for seed in (101,36117):
                f.write(json.dumps(run(profile,seed),allow_nan=False)+'\n');f.flush()
