"""Finite-word sensitivity of the explicit 2.25-period optical filter bank.

An individual compressor channel sees the generated idlers of a native row.
Its phase and gain at its own wanted carrier can be calibrated once. Vary the
physical unitary MZI couplers, relative path delays and center-frequency trims.
All used contributions are summed into the same native rail. Estimates here
isolate terminal imperfections and apply to an iid row-vector stress model.
"""
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
from scipy.linalg import expm

from mux import T_PS, factored, topology
import routing
import tiles

HERE=Path(__file__).resolve().parent
NATIVE=132


@lru_cache(maxsize=8)
def idler_variance(target_rows,length):
    """Expected power of each generated side tooth, for independent element weights."""
    native=np.arange(NATIVE)-(NATIVE-1)/2
    displacement=np.arange(NATIVE)[:,None]-np.arange(NATIVE)[None,:]
    out=[]
    for r in target_rows:
        target=r+.5
        emitted=target+displacement
        trim=tiles.mismatch(routing.CARD,0,target)
        best=tiles.transfer_power(routing.CARD,length,tiles.mismatch(routing.CARD,native,target)-trim)
        actual=tiles.transfer_power(routing.CARD,length,tiles.mismatch(routing.CARD,native[None,:],emitted)-trim)
        powers=actual/best[:,None]/NATIVE
        out.append(np.bincount(131+displacement.ravel(),weights=powers.ravel(),minlength=263))
    return np.array(out)


def spectral_perturbation(f,rows,rng,coupler_sigma,phase_sigma,delay_fs,m=256,d=4,b=9):
    """MZI node matrices are products of two lossless splitters and a differential delay."""
    spec=topology(m,d,b)
    rng_phase=rng.normal
    h=np.ones((len(rows),len(f)),complex)
    for exp in range(int(np.log2(d)),int(np.log2(m))):
        classes=np.arange(2**exp)
        actual=rows%len(classes)
        upper=(rows//len(classes))%2==0
        eta=np.clip(.5+rng.normal(0,coupler_sigma,(2,len(classes))),.01,.99)
        t1,t2=np.sqrt(eta[:,actual])
        r1,r2=np.sqrt(1-eta[:,actual])
        dt=rng_phase(0,delay_fs*1e-3/T_PS,len(classes))[actual]
        phase=rng_phase(0,phase_sigma,len(classes))[actual]
        z=np.exp(-2j*np.pi*((f[None,:]-actual[:,None])/(2*len(classes))+dt[:,None]*f[None,:])-1j*phase[:,None])
        a=np.where(upper,t1*t2,t2*r1)
        z_coeff=np.where(upper,r1*r2,-t1*r2)
        h*=a[:,None]+z_coeff[:,None]*z
    # Static DFT common to all rows. A unitary perturbation models its small
    # splitting and phase errors, preserving the four-port energy bound.
    s=np.arange(d)
    dft=np.exp(2j*np.pi*s[:,None]*s/d)/np.sqrt(d)
    error=rng.normal(size=(d,d))+1j*rng.normal(size=(d,d))
    test=expm((error-error.T.conj())*coupler_sigma/np.sqrt(2*d))@dft
    q=np.array(spec['repetitions_by_arm'])
    join=q/np.linalg.norm(q)
    join_noisy=join*(1+rng.normal(0,coupler_sigma,d))
    join_noisy/=np.linalg.norm(join_noisy)
    outer=np.zeros_like(h)
    for arm,n in enumerate(q):
        nominal=np.full(n,1/np.sqrt(n))
        split=nominal*(1+rng.normal(0,coupler_sigma,n))
        combine=nominal*(1+rng.normal(0,coupler_sigma,n))
        split/=np.linalg.norm(split)
        combine/=np.linalg.norm(combine)
        times=np.arange(n)+arm/d+rng.normal(0,delay_fs*1e-3/T_PS,n)
        tap_phases=rng.normal(0,phase_sigma,n)
        amplitude=split*combine*np.exp(-1j*tap_phases)
        hold=amplitude@np.exp(-2j*np.pi*times[:,None]*f[None,:])
        outer+=join_noisy[arm]*test[arm,rows%d,None]*hold[None,:]
    return h*outer


def trial(rows,n,seed,sigma,lmm):
    rows=np.array(rows)
    rng=np.random.default_rng(seed)
    # Each source comprises one finite native word plus the distributed QPM
    # walk-off. Here the rectangular input is convolved by the path spread,
    # and each row's idler amplitudes follow the measured-card weak DFG ratios.
    nfft=5*n
    f=np.fft.fftfreq(nfft,1/n)
    lag=np.arange(-131,132)
    var=idler_variance(tuple(rows),lmm)
    coeff=np.sqrt(var/2)*(rng.normal(size=var.shape)+1j*rng.normal(size=var.shape))
    fourier=np.zeros((len(rows),n),complex)
    fourier[np.arange(len(rows))[:,None],(rows[:,None]+lag[None,:])%n]=coeff
    period=np.fft.ifft(fourier,axis=1)*n
    source_len=(lmm*(routing.CARD['ng_high']-routing.CARD['ng_idler'])/.299792458)/T_PS
    walk=max(1,round(n*source_len))
    envelope=np.convolve(np.ones(n),np.ones(walk)/walk)
    field=np.zeros((len(rows),nfft),complex)
    start=n//2
    field[:,start:start+len(envelope)]=np.take(period,np.arange(len(envelope))%n,axis=1)*envelope
    field=np.fft.fft(field,axis=1)
    beg=start+len(envelope)
    field*=np.exp(2j*np.pi*f[None,:]*beg/n)
    fcenter=rows*nfft//n
    ideal=factored(f,rows)
    pert=spectral_perturbation(f,rows,rng,*sigma)
    centeridx=np.arange(len(rows)),fcenter
    pert*= (ideal[centeridx]/pert[centeridx])[:,None]
    ideal_out=np.fft.ifft(ideal*field,axis=1)[:,:n]
    actual_out=np.fft.ifft(pert*field,axis=1)[:,:n]
    time_error=actual_out-ideal_out
    # Distinct row signals have unrelated complex weights. The summed time
    # wave measures a full rail, whereas the RSS over rows is lower variance.
    roi=lambda x: float(np.linalg.norm(x))
    rail_error=roi(time_error.sum(axis=0))/roi(ideal_out.sum(axis=0))
    rss_error=roi(time_error)/roi(ideal_out)
    native_spectrum=np.fft.fft(time_error.sum(axis=0))/n
    outside=np.ones(n,bool)
    outside[np.arange(-66,66)%n]=False
    leak=np.linalg.norm(native_spectrum[outside])/np.linalg.norm(np.fft.fft(ideal_out.sum(axis=0))/n)
    return dict(rail_error=rail_error, row_rss_error=rss_error, outside_native_error=float(leak))


def main():
    rows=np.rint(np.linspace(-66,65,24)).astype(int).tolist()
    priors=[(.0,.0,0.),(.0025,.005,.5),(.005,.01,1.),(.01,.025,2.),
            (.01,.05,5.),(.02,.05,5.),(.04,.1,15.),
            (.0,.025,0.),(.01,0.,0.),(.0,0.,2.),(.0,0.,10.)]
    panels=[]
    for lmm in (8.,10.,12.):
        for prior in priors:
            tests=[trial(rows,1024,40649+seed,prior,lmm) for seed in range(16)]
            quant={k:{'median':float(np.median([j[k] for j in tests])),
                      'p90':float(np.percentile([j[k] for j in tests],90))} for k in tests[0]}
            panels.append(dict(length_mm=lmm,split_power_stdev=prior[0],phase_stdev_rad=prior[1],
                               residual_group_delay_stdev_fs=prior[2],tests=len(tests),metrics=quant))
        (HERE/'tolerances.json').write_text(json.dumps(dict(native_rows_sampled=rows,method='Centrally gated direct finite packet; once-calibrated center response per input arm; per-site uncorrelated tolerances; generated off-grid idlers included; no complete-chip qualification.',panels=panels),indent=2)+'\n')
    print('evaluated',sum(i['tests'] for i in panels),'perturbed passive WDM-bank and native-word cases')


if __name__=='__main__':
    main()
