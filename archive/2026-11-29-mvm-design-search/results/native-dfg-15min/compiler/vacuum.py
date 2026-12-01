"""Spontaneous native-idler photons for the finite-packet, undepleted pump.

Evaluate the loaded study's compiled schedules/masks in the adjoint picture.
Reversed normal-ordered noise collects the squared creation coefficients on
every independent data-mode vacuum port: the input and each lossy round trip.
A clipped idler slot or passive output combiner contributes annihilation-only
vacuum when first injected. Its subsequent nonlinear interactions are included
through the propagating adjoint. SOA gain here is nominal and frequency flat.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'loaded'))
from study import Stage, N


def covariance(stage):
    n, ns = N, stage.ns
    t = np.arange(ns)
    native = np.exp(-2j*np.pi*np.arange(n)[:,None]*t/ns)/np.sqrt(ns)
    cov = np.zeros((n,n),complex)
    for branch, fields in enumerate(stage.fields):
        u = np.zeros((n,ns+stage.ext), complex)
        u[:,:ns] = native*stage.reg[branch,:,None]*stage.amp/np.sqrt(stage.B)
        v = np.zeros_like(u)
        for i in range(stage.H-1,-1,-1):
            if i < stage.H-1:
                cov += (1-stage.ds**2)*(v@v.conj().T)
                v *= stage.ds
                back = np.zeros_like(u)
                back[:,stage.up:] = u[:,:-stage.up]*stage.di
                u = back
            z = fields[i]
            angle = abs(z)
            sinhc = np.ones_like(angle)
            np.divide(np.sinh(angle),angle,out=sinhc,where=angle>0)
            si,co = z*sinhc,np.cosh(angle)
            u,v = u*co+v*si.conj(),u*si+v*co
        cov += v@v.conj().T
    return cov


def evaluate(seed, branches, db, brightness, up):
    rg = np.random.default_rng(np.random.SeedSequence([seed,N]))
    weights = rg.normal(size=(2,N,N))
    weights /= np.linalg.norm(weights,axis=-1,keepdims=True)
    gain = 10**(db/10)
    cov, trans = [],[]
    for w in weights:
        st = Stage(w,branches,db,brightness,.032,{2:2500,4:1200,8:1000}[branches],up,.8,.72,7,2)
        cov.append(covariance(st))
        trans.append(st.flow(np.eye(N),None).T*np.sqrt(gain))
    # A phase conjugator propagates the complex conjugate of the incident noise.
    first = gain*cov[0]
    second = gain*cov[1]
    pair = second + trans[1]@first.conj()@trans[1].conj().T
    signal = brightness*np.linalg.norm(weights[1]@weights[0])**2
    def row(a):
        return np.diag(a).real
    return dict(seed=seed, branches=branches, gain_db=db, brightness=brightness, temporal_upsample=up,
        pre_soa_spontaneous_photons_per_native_mode=[float(x.trace().real/N) for x in cov],
        post_soa_mean_spontaneous_photons_per_native_mode=[float(row(x).mean()) for x in (first,second)],
        max_post_soa_spontaneous_photons_per_native_mode=max(float(row(x).max()) for x in (first,second)),
        two_stage_spontaneous_relative_rms=float(np.sqrt(pair.trace().real/signal)),
        two_stage_nominal_soa_ase_relative_rms=float(np.sqrt((gain-1)*(N+np.linalg.norm(trans[1])**2)/signal)),
        pre_soa_lower_bound_from_coherent_inputs_per_mode=[float(np.linalg.norm(q)**2/(gain*N)) for q in trans])


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',default='vacuum.jsonl')
    ap.add_argument('--up',type=int,default=4)
    args=ap.parse_args()
    with (HERE/args.output).open('w') as f:
        for b in (4,2,8):
            for db,bright in ((25.,180000),(26.,140000),(27.,180000),(23.,140000)):
                for seed in (101,36117):
                    rec=evaluate(seed,b,db,bright,args.up)
                    f.write(json.dumps(rec,allow_nan=False)+'\n')
                    f.flush()
