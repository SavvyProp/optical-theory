"""Fit candidate *nonunique* longitudinal type-0 QPM envelopes from Fig 4c.

Intensity-only fitting cannot establish the true phase or bright-loaded
response. Two compatible envelope classes are retained for propagation tests.
"""
import argparse,json
import numpy as np
from scipy.optimize import least_squares
from spectrometer import figure
from loaded import HERE

def fit(pdf):
    wl,it,peak,tau,_=figure(pdf)
    x=2*(299792.458/wl-299792.458/peak)*tau
    # Measured SHG sweep, no extrapolation; 280 equally spaced sample points.
    xx=np.linspace(x[-1],x[0],280)
    yy=np.interp(xx,x[::-1],it[::-1])
    profiles=[]
    for m in (24,36):
        z=(np.arange(m)+.5)/m-.5
        # Sign convention matches the walkoff code.
        E=np.exp(-2j*np.pi*xx[:,None]*z)*np.sinc(xx/m)[:,None]/m
        for seed in (557,1319):
            rng=np.random.default_rng(seed)
            def unpack(a):return a[:m]+1j*a[m:]
            def residual(a):
                h=unpack(a);resp=E@h
                # Fit measured amplitude with a finite mark precision near zeros.
                mis=(abs(resp)**2-yy)/np.sqrt(.015+yy)
                reg=.003*np.diff(h)
                return np.r_[mis,reg.real,reg.imag]
            def jac(a):
                h=unpack(a);resp=E@h
                gl=resp.conj()[:,None]*E*2/np.sqrt(.015+yy)[:,None]
                j=np.column_stack((gl.real,-gl.imag))
                diff=.003*np.diff(np.eye(m),axis=0)
                return np.vstack([j,np.block([[diff,np.zeros_like(diff)],[np.zeros_like(diff),diff]])])
            par=np.r_[np.ones(m)+.5*rng.normal(size=m),rng.normal(size=m)]
            f=least_squares(residual,par,jac=jac,max_nfev=200,ftol=1e-9,xtol=1e-9)
            h=unpack(f.x);h/=np.mean(h)
            pred=abs(E@h)**2
            profiles.append(dict(segments=m,seed=seed,normalized_profile_re=h.real.tolist(),normalized_profile_im=h.imag.tolist(),
                intensity_rms=float(np.sqrt(np.mean((pred-yy)**2))),intensity_max_error=float(max(abs(pred-yy))),
                full_normalized_aperture_area=float(np.mean(abs(h)**2)),max_segment_chi_relative_to_peak=float(max(abs(h)))))
    return dict(phase_is_unmeasured=True,source='https://arxiv.org/html/2608.20619v1',
        central_lobe_equivalent_ps=float(tau),profiles=profiles)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('pdf');aa=p.parse_args()
    r=fit(aa.pdf)
    with (HERE/'type0-fit.json').open('w') as dst:json.dump(r,dst,indent=2)
    for k in r['profiles']:print(k['segments'],k['seed'],k['intensity_rms'],k['full_normalized_aperture_area'])
