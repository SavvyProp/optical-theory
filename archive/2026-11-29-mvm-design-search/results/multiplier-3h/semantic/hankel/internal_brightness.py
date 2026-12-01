"""Trade internal data loading against gain noise without changing external brightness."""
import json
import sys
from datetime import datetime,timezone
from itertools import product

import numpy as np

from coherent_bands import OUT,dense,fit,relative
from multimode_load import run_stage
from subvisits import HNU_DATA,cheap_counts

def noise(scale,fraction,k):
    terminal_gain=scale*scale/fraction
    excess=(terminal_gain*sum(k)*(10**(.5/10)-1)+terminal_gain-1)/60000
    return float(excess)

def candidates(n):
    return [(fraction,mult) for fraction,mult in product((.03125,.0625,.125,.25,.5,1.),(.125,.25,.5,1.))]

def run(number,parent,mode):
    out=[]
    for n in (8,16,24):
        gen=np.random.default_rng(897410+n)
        x=np.exp(1j*gen.uniform(-np.pi,np.pi,(6,n)))*gen.uniform(0,np.sqrt(3),(6,n))
        mats=dense(n,261126); masks=[]
        expected=x@mats[0].T@mats[1].T
        row_gain=np.sum(mats[1]**2)/n
        for j,w in enumerate(mats):
            h,s,_=fit(w,n,19017+n*97+j,training='unitary',maxiter=450)
            masks.append((h,s,cheap_counts(h,n,s,'all',True)))
        for f,mult in candidates(n):
            y=x.copy();rows=[]
            for (h,s,base),w in zip(masks,mats):
                k=np.maximum(1,np.rint(base*mult).astype(int))
                y,ledger=run_stage(h,s,k,y*np.sqrt(f),mode);y/=np.sqrt(f)
                # Scale the actual loaded extraction power to the external
                # field encoding. Charge ideal terminal amplifier added power.
                output_power=60000*HNU_DATA*np.mean(np.sum(abs(y)**2,axis=1))
                terminal=output_power*(1-f/s**2)/(.121*n*n)
                rows.append(dict(subvisits=k.tolist(),visits=int(k.sum()),scale=s,
                            scalar_mode_min=ledger['worst_returned_mode_fidelity'],terminal_gain_db=10*np.log10(s**2/f),
                            complex_variance=noise(s,f,k),pump=ledger['loaded_pump_fj_mac'],signal=ledger['loaded_inline_signal_fj_mac'],
                            terminal=terminal,total=ledger['loaded_pump_fj_mac']+ledger['loaded_inline_signal_fj_mac']+terminal))
            var=rows[1]['complex_variance']+rows[0]['complex_variance']*row_gain
            system=relative(y,expected)
            complex_noise=np.sqrt(var/np.mean(abs(expected)**2))
            out.append(dict(width=n,internal_photon_fraction=f,count_ratio=mult,pump_teeth=2*n-1,mean_macs_per_visit=n*n/np.mean([r['visits'] for r in rows]),
                     systematic_loaded_pair_error=system,full_complex_noise_pair_rms=complex_noise,real_quadrature_noise_pair_rms=complex_noise/np.sqrt(2),
                     rss_pair_full_complex=np.sqrt(system**2+complex_noise**2),rss_pair_single_quadrature=np.sqrt(system**2+complex_noise**2/2),
                     stages=rows,mean_partial_fj_mac=np.mean([r['total'] for r in rows])))
        print(n, sorted([r for r in out if r['width']==n],key=lambda r:r['rss_pair_full_complex'])[0]['rss_pair_full_complex'],flush=True)
    best={}
    for n in (8,16,24):
        g=[a for a in out if a['width']==n]
        pts=[a for a in g if a['rss_pair_full_complex']<=.1]
        best[str(n)]=dict(qualified_count=len(pts),lowest_error=min(a['rss_pair_full_complex'] for a in g),
                          best_passing=min(pts,key=lambda a:a['mean_partial_fj_mac']) if pts else None)
    final=dict(sequence=number,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent=parent,
        name="Lower the internal two-color brightness and restore the fixed external comb after depleted propagation",
        construction="Price a passive input tap to attenuate native data internally by fraction f in power, followed by real two-band loaded evolution, uniform per-visit loss restoration, and terminal gain s²/f restoring the specified external field. Sweep f and the per-mask subdivision of inverse-programmed Hankel factors. Reuse with "+mode+" pulse normalization within each mask. This preserves identical external ports across N and f.",
        hypothesis="The beneficial weak-pulse energy regime rejected at the shared external 60k photons/unit can be recovered at a lower internal photon count without losing the two-stage precision budget to amplified spontaneous emission.",
        falsifier="Compute loaded deterministic error using six bounded complex vectors, independent dense matrices, then charge quantum-limited phase-insensitive amplifier noise on both physical rails for every visit and the full terminal gain. Matrices and widths fixed across variants; sweep internal loading only. A pair passes the conditional screen only if the noise-plus-systematic complex field error is <=10%.",
        assumptions="Fresh arbitrary W pair. Reusing a pump within a mask incurs .8 dB return and the lost usable pump mode; no multi-column mechanical discount. Data and sum-frequency colored photons charged separately, all amps assumed 12.1% wall at both colors, noise is ideal spontaneous emission with the same spectral modes, excluding all excess ASE and filtering loss. For per-visit least-favorable comparable noise on both rails, the linearization about ideal unitary propagation propagates isotropic covariance, where each coordinate admits added complex field variance ((s²/f)L(G−1)+s²/f−1)/60000. Native coherent shot noise of original source and reduced quantum pump-state purity omitted. Saturation, routing/controls/filter, carrier locking and in-guide physical coefficients remain unverified. This is a loaded partial energy and optimistic noise scenario.",
        best=best,rows=out)
    (OUT/f'proposal-{number:03}.json').write_text(json.dumps(final,indent=2)+'\n')
if __name__=='__main__':run(int(sys.argv[1]),*sys.argv[2:])
