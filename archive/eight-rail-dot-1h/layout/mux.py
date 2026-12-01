"""Passive small-radix combiner for a finite dot-product source and a gated native word.

All frequencies are expressed in units of the 24 GHz native pitch and times in
units of its reciprocal. The source at a given row can contain any idler up to
131 native pitches from that row. Unused inputs are dark. Frequencies outside
the 132-tooth grid are propagated in the finite-pulse tests.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
T_PS = 1000/24
NATIVE = 132
C_MM_PS = .299792458
NG = 2.2


def geometric(x, length):
    """Unit-normalized finite causal sequence with response Σ exp(-2πinx)/N."""
    x = np.asarray(x)
    frac = x - np.rint(x)
    return np.exp(-1j*np.pi*(length-1)*frac)*np.sinc(length*frac)/np.sinc(frac)


def topology(m=256, d=4, b=9):
    if min(m,d,b) < 1 or 2**round(np.log2(m)) != m or 2**round(np.log2(d)) != d or d > m or b < d:
        raise ValueError("Use powers of two for M,D, 1 ≤ D ≤ M and H = (b/D)T ≥ T.")
    qs = [len(range(r,b,d)) for r in range(d)]
    normalizer = np.sqrt(d*np.dot(qs,qs))
    simple_nodes = sum(min(2**s,NATIVE) for s in range(int(np.log2(d)),int(np.log2(m))))
    delay_T = sum(min(2**s,NATIVE)/2**(s+1) for s in range(int(np.log2(d)),int(np.log2(m))))
    # G outputs of a lossless radix-2 butterfly, equal-delay F couplers for
    # the per-arm repetitions and a reciprocal weighted final combiner.
    dft_couplers = d*int(np.log2(d))//2
    holds = sum(2*(q-1) for q in qs)
    hold_depth = 2*int(np.ceil(np.log2(max(qs)))) if max(qs)>1 else 0
    # q-way split and reciprocal combiner, with path lengths 0,T,...,(q-1)T.
    delay_T += sum(q*(q-1)/2 for q in qs) + sum(r/d for r in range(d))
    couplers = 2*simple_nodes + dft_couplers + holds + d-1
    return dict(taps_per_period=m, row_classes=d, subintervals=b, H_over_T=b/d,
                repetitions_by_arm=qs, normalization=normalizer, headroom_db=float(20*np.log10(normalizer/b)),
                trees_all_binary_nodes=simple_nodes, static_dft_couplers=dft_couplers,
                repetition_split_and_join_couplers=holds, final_weighted_couplers=d-1,
                couplers_per_rail=couplers, physical_delay_difference_sum_mm_per_rail=delay_T*T_PS*C_MM_PS/NG,
                worst_coupler_depth=2*int(np.log2(m//d))+int(np.log2(d))+hold_depth+int(np.log2(d)))


def factored(f, rows, m=256, d=4, b=9):
    spec=topology(m,d,b)
    f=np.asarray(f)
    rows=np.asarray(rows)
    offsets=f[None,:]-rows[:,None]
    inner=geometric(offsets/m,m//d)
    # The unitary d-port DFT is followed by a delay and taps on each phase arm.
    hold=np.zeros_like(inner)
    for s,q in enumerate(spec["repetitions_by_arm"]):
        delay=np.exp(-2j*np.pi*s*offsets/d)
        hold+=q/spec["normalization"]*delay*geometric(f, q)[None,:]
    return inner*hold


def passivity_and_agreement(m,d,b):
    bins=np.arange(-NATIVE//2,NATIVE//2,dtype=int)
    f=np.linspace(-1.5*NATIVE,1.5*NATIVE,8001)
    h=factored(f,bins,m,d,b)
    spec=topology(m,d,b)
    exact=(b/spec['normalization'])*geometric((f[None,:]-bins[:,None])/m,b*m//d)
    max_discrepancy=float(np.max(np.abs(h-exact)))
    max_norm_sq=float(np.max(np.sum(abs(h)**2,axis=0)))
    if max_discrepancy>1e-10 or max_norm_sq>1+1e-10:
        raise ValueError((max_discrepancy,max_norm_sq))
    return dict(max_frequency_error=max_discrepancy,worst_frequency_sum_power=max_norm_sq)


def timing_trial(m,d,b,qpm_spread=0.133,oversample=1024,seed=6001,window="rect"):
    """Filter a single row carrying 263 generated idlers, including the whole tail.

    The emitted carrier envelopes are a rectangular period convolved with a
    top-hat walk-off or with a smooth takeoff. The row integral is defined at
    the actual emitted field. This isolates passive capture from previously
    incurred nonlinear errors in the integral.
    """
    spec=topology(m,d,b)
    rng=np.random.default_rng(seed)
    lags=np.arange(-131,132)
    coeff=(rng.normal(size=lags.size)+1j*rng.normal(size=lags.size))/np.sqrt(2)
    coeff[lags==0]=4+2.15j
    osc=np.zeros(oversample,dtype=complex)
    osc[lags%oversample]=coeff
    single=np.fft.ifft(osc)*oversample
    pad=7*oversample
    in_samples=np.zeros(pad,complex)
    start=oversample
    in_samples[start:start+oversample]=single
    width=max(1,round(qpm_spread*oversample))
    if window=="rect":
        # Causal linear source walk-off with common envelope per idler.
        envelope=np.convolve(np.ones(oversample),np.ones(width)/width)
    elif window=="sharp":
        # Delayed second group of components with a finite tail; useful for alias stress.
        envelope=np.r_[np.ones(oversample),np.full(width,.17)]
    else:
        raise ValueError(window)
    in_samples[start:start+len(envelope)]=envelope*np.resize(single,len(envelope))
    desired=np.sum(in_samples)/oversample
    freq=np.fft.fftfreq(pad,1/oversample)
    transfer=factored(freq,[0],m,d,b)[0]
    output=np.fft.ifft(np.fft.fft(in_samples)*transfer)
    # Earliest full integration is just after the last source sample. Round to
    # a grid step; all waveforms including nonperiodic ends are in the record.
    capture=start+len(envelope)
    gated=output[capture:capture+oversample]
    scale=d/spec['normalization']
    # h_tap = 1/(M/D sqrt(D Σq²)); continuous approximation dt=1/M.
    expected=desired*scale
    num=np.linalg.norm(gated-expected)/np.sqrt(oversample)
    return dict(seed=seed,source_spread_in_T=qpm_spread,source_envelope=window,
                field_capture_scale=float(scale),capture_power_loss_db=float(-20*np.log10(scale)),
                plateau_margin_ps=(b/d-2-qpm_spread)*T_PS,
                gated_relative_field_rms=float(num/abs(expected)),
                before_shutter_fraction_outside_word=float(1-np.sum(abs(gated)**2)/np.sum(abs(output)**2)),
                node_count=m,oversampling=oversample)


def finite_filter_control(kind):
    """One *wanted* carrier with one rectangular native word and no spurious idlers."""
    n=1024;total=16*n
    x=np.zeros(total)
    x[2*n:3*n]=1.
    f=np.fft.fftfreq(total,1/n)
    if kind=="brickwall":
        h=np.abs(f)<=.5
    elif kind=="dft":
        # Remove mean group delay to register centered packet.
        h=geometric(f/256,256)*np.exp(1j*np.pi*f*(255/256))
    else:
        raise ValueError(kind)
    y=np.fft.ifft(np.fft.fft(x)*h)
    sc=np.vdot(y,x)/np.vdot(y,y)
    return dict(filter=kind,full_record_rms_at_unit_gain=float(np.linalg.norm(x-y)/np.linalg.norm(x)),
                full_record_rms_best_constant=float(np.linalg.norm(x-sc*y)/np.linalg.norm(x)))


if __name__=="__main__":
    panels=[]
    for m in (256,512):
        for d,b in ((1,1),(1,2),(8,17),(4,9),(4,11),(1,3)):
            result=dict(topology=topology(m,d,b),grid_check=passivity_and_agreement(m,d,b))
            result["packet_trials"]=[timing_trial(m,d,b,w,2048,s,shape) for w in (.0,.133,.20) for s in (601,929) for shape in ("rect","sharp")]
            panels.append(result)
    out=dict(frequency_unit_ghz=24., controls=[finite_filter_control(s) for s in ("brickwall","dft")],panels=panels)
    (HERE/"mux.json").write_text(json.dumps(out,indent=2)+"\n")
