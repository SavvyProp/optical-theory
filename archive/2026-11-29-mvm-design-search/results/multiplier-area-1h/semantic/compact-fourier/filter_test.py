"""Finite-packet native-output filter test for the simultaneous, multi-tone DFG."""
from argparse import Namespace
import json
from pathlib import Path
import numpy as np
from simultaneous import HERE, run


def measure(full,n,spacing,guard_ps,roll_bins):
    # Place the output comb packet in a much longer empty frame. Model a smooth real passband
    # with flat group delay. Use half of the empty spectral interval on either side for rolloff.
    y=np.fft.ifft(full)*len(full);s=len(full)
    g=round(s*guard_ps/40)
    cyc=np.arange(-g,s+g)%s
    frames=12; offset=4*s
    signal=np.zeros(frames*s,complex)
    signal[offset-g:offset+s+g]=y[cyc]
    f=np.fft.fftfreq(len(signal),1/s)
    pad=(spacing-n)/4.
    low=-pad-.5;high=n-1+pad+.5
    H=np.clip(np.minimum((f-low)/roll_bins+.5,(high-f)/roll_bins+.5),0,1)
    H=.5-.5*np.cos(np.pi*H)
    out=np.fft.ifft(H*np.fft.fft(signal))
    held=out[offset:offset+s];wanted=np.zeros_like(full);wanted[:n]=full[:n]
    target=np.fft.ifft(wanted)*s
    spec=np.fft.fft(held)/s
    denom=np.linalg.norm(target)
    return dict(full_rms=float(np.linalg.norm(held-target)/denom),
        projected_rms=float(np.linalg.norm(spec[:n]-full[:n])/np.linalg.norm(full[:n])),
        outside_native_fraction=float(np.sum(abs(spec[n:])**2)/np.sum(abs(spec)**2)),
        outside_packet_power_fraction=float(1-np.sum(abs(held)**2)/np.sum(abs(out)**2)),
        offset_gain_db=float(20*np.log10(abs(np.vdot(target,held))/denom**2)))


def collect(fn):
    row=json.loads((HERE/fn).read_text());p=row['params'];n=p['width']
    p.update(out='',calls=4,inputs='complex_iq');collected=[]
    def capture(full):
        if len(collected)<8: collected.append(full[0].copy())
    run(Namespace(**p),capture)
    # Synthetic edge mode with the cross-converted sidebands from a physical weak-equal twin input.
    ns=96*n;phi=np.exp(2j*np.pi*np.arange(ns)*(2 if p.get('tight') else 3)*n/ns)
    factor=p['angle']*(1+phi.conj())*np.sinc(p['angle']*abs(1+phi)/np.pi)
    edge=np.fft.fft((.3+.7*phi)*factor)/ns
    tests=[]
    for label,inputs in [('sampled_DFG',collected),('edge', [edge])]:
        for guard in (0,5,10):
            m=[measure(raw,n,(2 if p.get('tight') else 3)*n,guard,2) for raw in inputs]
            tests.append(dict(input=label,guard_ps_each_side=guard,count=len(m),
                worst={k:(min(v[k] for v in m) if k=='offset_gain_db' else max(v[k] for v in m)) for k in m[0]}))
    return dict(file=fn,settings=p,rows=tests)
if __name__=='__main__':
    z=[collect(f) for f in ['two-tone-001.json','tight64-first.json']]
    (HERE/'native-output-filter-test.json').write_text(json.dumps(dict(cases=z,
        scope='Isolated DFG packet, measured complete nonlinear output spectra and a synthetic edge input. Finite-passband flat-phase filter at native output. Guard variants assume actual extra optical illumination and are sensitivities only. No SFG register filter transients, adjacent vector tails or dispersive causal group-delay error.'),indent=2)+'\n')
