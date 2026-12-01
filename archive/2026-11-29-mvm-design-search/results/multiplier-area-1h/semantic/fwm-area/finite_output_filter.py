"""Finite 40 ps output packets passing a continuous-frequency native passband.

Keep original optical frequencies and a clean single-period native comb output.
The DFG2 raw field contains desired and unwanted linear pair products. Propagate
an isolated finite write packet through a bandwidth-limited, ideally flat phase
filter; report both the native projection and the complete output envelope.
"""

import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


def case(n,m,stride_factor=1,guard_fraction=0.,edge_bins=0.,kind='complex_gaussian',seed=8132):
    # Embed a finite rectangular packet and sample its continuous optical spectrum
    # at 1/16th of a tooth separation. Dispersion is zero, advantageous to the filter.
    stride=n*stride_factor
    samples=4*(stride*m+n)
    total=16*samples
    dt=1/samples
    extra=round(guard_fraction*samples)
    idx=np.arange(-extra,samples+extra)
    lo=total//2-len(idx)//2
    window=slice(lo+extra,lo+extra+samples)
    t=idx*dt
    f=np.fft.fftfreq(total,dt)
    # In guarded examples spend up to one quarter of the available separation on
    # each edge; no desired carrier is lost. Model passband cutoff/transition.
    gap=1+max(0,stride-n)
    a=-(1+gap)/4; b=(n-1)+(1+gap)/4
    H=((f>=a)&(f<=b)).astype(float)
    if edge_bins:
        for ch,sgn in [(a,1),(b,-1)]:
            z=sgn*(f-ch)/edge_bins
            keep=(abs(z)<.5)
            H[keep]=.5+.5*np.sin(np.pi*z[keep])
    rg=np.random.default_rng(seed)
    w=rg.normal(size=(n,n))+1j*rg.normal(size=(n,n));w/=np.linalg.norm(w,axis=1,keepdims=True)
    x=rg.normal(size=n)+1j*rg.normal(size=n)
    if kind=='one_hot': x=np.zeros(n);x[0]=1
    if kind=='edge_output': x=np.zeros(n);x[0]=1;w=np.eye(n)
    ideal=w@x
    bins=np.arange(-(m-1)*stride,(m-1)*stride+n)
    raw=np.zeros(len(bins),complex)
    for row in range(0,n,m):
        for l in range(m):
            for lp in range(m):raw[(l-lp)*stride+row+l-bins[0]]+=ideal[row+lp]
    short=np.zeros(samples,complex);short[bins%samples]=raw
    field=np.zeros(total,complex)
    field[lo:lo+len(idx)]=(np.fft.ifft(short)*samples)[idx%samples]
    output=np.fft.ifft(H*np.fft.fft(field))
    crop=output[window]
    modes=np.fft.fft(crop)/samples
    desired_freq=np.zeros(samples,complex);desired_freq[:n]=ideal
    desired=np.fft.ifft(desired_freq)*samples
    err=np.linalg.norm(modes[:n]-ideal)/np.linalg.norm(ideal)
    outside=np.sum(abs(modes[n:])**2)/np.sum(abs(modes)**2)
    clipping=np.sum(abs(output)**2)-np.sum(abs(crop)**2)
    return dict(width=n,rows_per_visit=m,stride_factor=stride_factor,guard_each_side_ps=guard_fraction*40,
                filter_cosine_transition_GHz=edge_bins*25,field=kind,
                native_projection_rel=err,full_packet_field_rel=np.linalg.norm(crop-desired)/np.linalg.norm(desired),
                sampled_native_field_gain_db=20*np.log10(abs(np.vdot(ideal,modes[:n]))/np.sum(abs(ideal)**2)),
                in_packet_outside_native_power=outside,released_energy_outside_40ps_fraction=clipping/np.sum(abs(output)**2))


if __name__=='__main__':
    rows=[case(n,m,sf,guard,edge,kind) for n,m,sf in ((32,4,1),(64,1,1),(64,2,1),(64,2,2),(64,4,1),(128,2,1))
          for guard in (0,.25,.5,1) for edge in (0,1) for kind in ('complex_gaussian','one_hot','edge_output')]
    (HERE/'finite-output-filter.json').write_text(json.dumps(rows,indent=2)+'\n')
