"""Weak-field cost of finite type-II acceptance and guide-length tradeoff.

This is a one-parameter, linear-dispersion mismatch, not a fitted device.
Bp is intensity FWHM along pump detuning with signal/idler equally detuned.
Ba is intensity FWHM along signal detuning with fixed pump and opposite idler.
Chirped gratings, higher dispersion, propagation loss and effective area are fixed
or omitted. Perfect matrix-specific static complex pre-emphasis is assumed.
"""
import csv
from pathlib import Path

import numpy as np


def evaluate(weight, bp, ba, length, tolerance):
    n = len(weight)
    freq = (np.arange(n)-(n-1)/2)*.025
    data, idler = freq[None,:],freq[:,None]
    mismatch = .88589294*length*((data+idler)/bp+(data-idler)/(2*ba))
    power = np.sinc(mismatch)**2
    ww = abs(weight)**2
    ww /= ww.sum()
    def scores(reg):
        shrink = power/(power+reg)
        # Rescale so the full target has unit least-squares projected gain.
        norm = np.sum(ww*shrink)
        rms = np.sqrt(np.sum(ww*(shrink/norm-1)**2))
        ratio = np.sum(ww*power/(power+reg)**2)/norm**2/length**2
        return float(rms),float(ratio)
    low,high=0.,1.
    if scores(high)[0]<tolerance:
        high=1e7
    for _ in range(40):
        mid = (low+high)/2
        if scores(mid)[0]<=tolerance:
            low=mid
        else:
            high=mid
    err,ratio=scores(low)
    return dict(error=err, penalty=ratio, min_pair_power_relative_to_nominal=float(length**2*power.min()),
                worst_exact_basis_cost=float(1/(length**2*power.min())))


if __name__=='__main__':
    n=64
    rg = np.random.default_rng(101)
    w = rg.normal(size=(n,n));w/=np.linalg.norm(w,axis=-1,keepdims=True)
    rows=[]
    for ba in (.303, .8, 1.6, 3.2, 6.4):
        for bp in (1.6, 3.2, 6.4, 100000.):
            for tol in (.0,.03,.08):
                scan=[]
                for length in np.arange(.15,1.001,.025):
                    scan.append(dict(length=float(length),**evaluate(w,bp,ba,length,tol)))
                rows.append(dict(native_fixed_pump_fwhm_thz=ba, pump_diagonal_fwhm_thz=bp,
                    allowed_relative_field_rms=tol, **min(scan,key=lambda r:r['penalty']),
                    full_length_penalty=scan[-1]['penalty']))
    out=Path(__file__).with_name('acceptance.csv')
    with out.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)
