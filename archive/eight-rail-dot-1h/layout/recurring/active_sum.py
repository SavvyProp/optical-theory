"""Low-gain phase-sensitive restoration inside a shared binary time-combiner."""
from pathlib import Path
import json
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'restoration'))
from amplifier import NativePSA, Pump, native_spectra, logical_coordinates


def test(k,gain,lmm,post_db=.26,challenge='dense',alpha=.01,photo=True):
    rng=np.random.default_rng(64292)
    amps=[NativePSA(Pump(nominal_gain_db=gain,length_mm=lmm,coupling=.6,return_db=1.7,
                         reads=96,guard_ps=2.0,terminal_pad=16.,feed_loading=1e-4),568291+i,photo_noise=photo) for i in range(int(np.log2(k)))]
    amp=amps[0]
    noisy=[];ideals=[]
    for call in range(12):
        parts=rng.normal(size=(k,1024))/np.sqrt(k)
        if challenge=='cancellation' and call%2:parts[1::2]=-parts[::2]
        ideal=parts.sum(axis=0)
        fields=[amp.spectrum_to_wave(native_spectra(p))*alpha for p in parts]
        # Independent native partials each occupy a physical input port to the
        # unitary time-combiner. Their vacuum fluctuations remain independent.
        if photo:fields=[v+amp.vacuum(v.shape) for v in fields]
        for depth,cell in enumerate(amps):
            trans=10**(-post_db/20)
            comb=[(x+y)/np.sqrt(2)*trans+(np.sqrt(1-trans**2)*cell.vacuum(x.shape) if photo else 0.)
                  for x,y in zip(fields[::2],fields[1::2])]
            fields=[cell.apply(x)[0] for x in comb]
        y=logical_coordinates(amp.wave_to_spectrum(fields[0])).real.ravel()/alpha
        if call>=3:
            noisy.append(y);ideals.append(ideal)
    X=np.stack(ideals);Y=np.stack(noisy)
    gain_eff=np.vdot(X,Y).real/np.vdot(X,X).real
    rms=np.linalg.norm(Y-X)/np.linalg.norm(X)
    calibrated=np.linalg.norm(Y/gain_eff-X)/np.linalg.norm(X)
    dark=[np.linalg.norm(y)/np.sqrt(len(y)) for x,y in zip(X,Y) if np.linalg.norm(x)==0]
    # meter() is the full eight-rail bank price for one temporal merge per rail.
    cost=sum(a.meter()['supplied_fj_mac']*(k//2**(j+1)) for j,a in enumerate(amps))
    return dict(k=k,nominal_gain_per_merge_db=gain,guide_length_mm=lmm,partial_amplitude=alpha,after_merge_loss_db=post_db,
                challenge=challenge,photo_noise=photo,observed_gain_db=float(20*np.log10(gain_eff)),absolute_rms=float(rms),
                best_scalar_corrected_rms=float(calibrated),unit_scale_dark_rms=float(np.mean(dark)) if dark else None,
                mean_additional_optical_pump_fj_mac=float(cost))


if __name__=='__main__':
    results=[]
    for k in (4,8):
        for gain in (3.3,4.2,5.2):
            for l in (1.5,3.,4.):
                for ch in ('dense','cancellation'):
                    results.append(test(k,gain,l,challenge=ch))
            (HERE/'active-sum-weak-feeds.json').write_text(json.dumps(results,indent=2)+'\n')
    print('tested',len(results),'restored weak-input optical combiners')
