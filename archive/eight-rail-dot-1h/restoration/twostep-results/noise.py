"""Quadrature noise and differential gain of two saturated physical PSA stages."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace
from pathlib import Path
import json
import numpy as np
from replay import target
from twostep import output_pair
from amplifier import N,native_spectra,logical_coordinates

HERE=Path(__file__).resolve().parent

def sync(src,dst):
    for a,b in zip([src.first,src.last],[dst.first,dst.last]):
        ca,cb=a.cell,b.cell
        cb.res=None if ca.res is None else ca.res.copy()
        cb.opacalls=ca.opacalls
        # Independent loss-vacuum readout is retained. Reference phase and
        # loop phase are disabled for the pure intrinsic noise figure probe.

def estimate(task):
    cfg,load,seed,reads=task
    c=target();cfg=dict(cfg,pair_reference_rms=0.,pair_loop_phase_rms=0.)
    opt=SimpleNamespace(**cfg)
    base=output_pair(opt,c,seed,photo_noise=False)
    ctrl=output_pair(opt,c,seed+7,photo_noise=False)
    plus=output_pair(opt,c,seed+11,photo_noise=False)
    minus=output_pair(opt,c,seed+19,photo_noise=False)
    internal=output_pair(opt,c,seed+23,photo_noise=True)
    actual=output_pair(opt,c,seed+47,photo_noise=True)
    rand=np.random.default_rng(seed)
    def mode(w):return logical_coordinates(base.wave_to_spectrum(w)).real.ravel()
    sig2=1/(4*c.brightness)
    G2=[];allnoise=[];portnoise=[];innoise=[];nominal=[];hottest=[]
    for j in range(reads):
        for d in [ctrl,plus,minus,internal,actual]:sync(base,d)
        x=rand.normal(size=N)
        if load=='dark':x*=0
        elif load=='bright-focus':
            x*=0;x[64]=np.sqrt(N)
        x*=10**(-c.loss_db/20)
        raw=base.spectrum_to_wave(native_spectra(x))
        v=rand.normal(size=N);v/=np.sqrt(np.mean(v**2));eps=2.e-6
        perturb=base.spectrum_to_wave(native_spectra(v))*eps
        p,_=plus.apply(raw+perturb)
        m,_=minus.apply(raw-perturb)
        Jv=(mode(p)-mode(m))/(2*eps)
        G2.append(float(Jv@Jv/(v@v)))
        expected,_=base.apply(raw)
        external=actual.vacuum(raw.shape)
        u,_=ctrl.apply(raw+external)
        w,_=internal.apply(raw)
        y,_=actual.apply(raw+external)
        a=mode(expected)
        allnoise.append(float(np.mean((mode(y)-a)**2))/sig2)
        portnoise.append(float(np.mean((mode(w)-a)**2))/sig2)
        innoise.append(float(np.mean((mode(u)-a)**2))/sig2)
        if x@x>0:nominal.append(abs(float(a@x/(x@x))))
        hottest.append(base.last.meter()['actual_peak_w_per_guide'])
    gain=np.mean(G2)
    return dict(settings=cfg,load=load,reads=reads,seed=seed,bright=c.brightness,
        differential_gain_db=float(10*np.log10(gain)),
        displacement_gain_db=float(20*np.log10(np.mean(nominal))) if nominal else None,
        relative_output_quadrature_variance=float(np.mean(allnoise)),
        noise_factor_db=float(10*np.log10(np.mean(allnoise)/gain)),
        intrinsic_loss_noise_referred_to_input_vacua=float(np.mean(portnoise)/gain),
        propagated_input_referred_to_input_vacua=float(np.mean(innoise)/gain),
        measured_second_peak_w=max(hottest))

if __name__=='__main__':
    f=json.loads((HERE/'frozen.json').read_text())['models']
    work=[(f[k],load,seed,24) for k in ['balanced','precision','low-peak'] for load in ['dark','bright-dense','bright-focus'] for seed in [657149,279893]]
    with ProcessPoolExecutor(3) as ex:r=list(ex.map(estimate,work))
    (HERE/'noise.json').write_text(json.dumps(r,indent=1)+'\n')
