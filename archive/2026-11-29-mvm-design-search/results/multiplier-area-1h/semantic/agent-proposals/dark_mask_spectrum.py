"""Compare simultaneous addressed teeth and the resolved spectrum of periodic mask delivery."""

import json
import numpy as np
from scipy import fft

from dark_auxiliary_fwm import HERE, mask_program


def spectrum(n, pitch, lap, oversample, seed):
    rng=np.random.default_rng(seed)
    w=rng.normal(size=(n,n))
    w/=np.linalg.norm(w,axis=1,keepdims=True)
    h=mask_program(w,9)
    s=oversample*n
    periods=lap*pitch/1000
    steps=int(round(periods*s))
    if abs(steps-periods*s)>1e-8:
        raise ValueError("Choose an integer sampled lap")
    tones=np.zeros((n,s),complex)
    tones[:,np.arange(1-n,n)%s]=h
    slot=fft.ifft(tones,axis=1)*s
    frame=np.zeros((n,steps),complex);frame[:,:s]=slot
    # Carriers are phase coherent across slots when lap contains an integer
    # number of native periods, as in the 25 GHz / 480 ps circuit.
    if not np.isclose(round(periods),periods):
        raise ValueError("Frame-phase accumulation must be included for noninteger laps")
    spec=abs(fft.fft(frame.ravel()))**2
    ordered=np.sort(spec)[::-1]
    cumulative=np.cumsum(ordered/ordered.sum())
    return dict(width=n, native_pitch_ghz=pitch, lap_ps=lap, addressed_carriers=2*n-1,
                spectral_grid_spacing_mhz=1e6/(n*lap), source_frame_ns=n*lap/1000,
                fraction_mask_energy_in_best_516_resolved_lines=float(cumulative[515]),
                resolved_lines_covering_90percent=int(np.searchsorted(cumulative,.90)+1),
                resolved_lines_covering_99percent=int(np.searchsorted(cumulative,.99)+1),
                oversample=oversample,sampled_nyquist_thz=pitch*s/2000)


if __name__=="__main__":
    report=dict(scope="One direct mask port. The dense W is fixed and its N distinct time slots repeat. Rectangular 40 ps windows, 480 ps lap, 25 GHz carrier spacing. Monochromatic reference tones counted separately. A fresh aperiodic matrix sequence has a continuum rather than this repeating discrete spectrum.",
                rows=[spectrum(n,25.,480.,s,261127) for n in (16,32,64) for s in (8,16)])
    (HERE/"dark-mask-resolved-spectrum.json").write_text(json.dumps(report,indent=2)+"\n")
