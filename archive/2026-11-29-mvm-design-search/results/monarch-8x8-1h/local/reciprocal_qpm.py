"""Real, mirror-symmetric apodization for bidirectional use without an equalizer.

For symmetric mismatch distribution a real symmetric grating gives a real
transfer with identical susceptibility in both directions. Bound each segment
coefficient to ±1. Minimize mean inverse pump power in the nodeless central
band. The integrand is convex wherever the positive real transfer is enforced.
Normalized longitudinal strengths can be implemented approximately by local
QPM duty/apodization; the optimized device has not been fabricated.
"""
from functools import lru_cache
import json
import numpy as np
from scipy.optimize import minimize, LinearConstraint
from phase_aperture import geometry,HERE

@lru_cache(maxsize=100)
def profile(pitch,tau,segments=24):
    assert segments%2==0
    # The two-dimensional waveguide is weakly dispersive; account for
    # quadratic frequency dependence during full propagation.
    f,_,_=geometry('crt')
    det=(f[:,None]+f[None,:]-70)*pitch/1000*tau
    x,counts=np.unique(np.round(det.ravel(),8),return_counts=True)
    # Cover drift by 4% of an inverse guide walkoff; prevent exact small
    # samples from hiding a zero between programmed teeth.
    xv=np.linspace(x.min()-.04,x.max()+.04,241)
    # An even K-piece symmetric grating of equal sections has a forced
    # field zero at normalized mismatch K/2. Keep that zero outside the band.
    segments=max(segments,2*int(np.ceil(max(abs(xv))+1)))
    hist=np.histogram(x,bins=np.linspace(xv.min(),xv.max(),len(xv)+1),weights=counts)[0].astype(float)
    hist+=.02*hist.mean()
    hist/=hist.sum()
    z=(np.arange(segments//2)+.5)/segments
    def operator(u):return 2*np.sinc(u[:,None]/segments)*np.cos(2*np.pi*u[:,None]*z)/segments
    A=operator(xv)
    # A short positive central segment has no blind pair within these bands.
    coeff=np.zeros(len(z));coeff[0]=1.
    def obj(a):
        y=A@a
        h=np.maximum(y,.0035)
        return np.sum(hist/h**2),-2*((hist/h**3)@A)
    res=minimize(obj,coeff,jac=True,method='SLSQP',bounds=[(-1.,1.)]*len(z),
        constraints=[LinearConstraint(A,.004,np.inf)],options={'maxiter':400,'ftol':1e-8})
    a=res.x
    H=operator(x)@a
    spread=np.average(1/H**2,weights=counts)
    return np.r_[a[::-1],a],float(np.min(H)),float(spread),res.message

if __name__=='__main__':
    out=[]
    for pitch in (12.5,25.,40.,50.):
        for length in (3.,5.,7.,10.,14.,21.):
            for material in ('chen','sidewall'):
                tau=(.164 if material=='chen' else 3.75034/21)*length
                coeff,minimum,price,status=profile(pitch,tau)
                eta21=20.44*2.1**2 if material=='chen' else 18.5
                slope=eta21*(length/21)**2*pitch/2000/price
                out.append(dict(material=material,pitch_ghz=pitch,length_mm=length,segments=len(coeff),minimum=minimum,
                       inverse_power_ratio=price,shape=coeff.tolist(),slope_per_pj=slope,optimizer_status=status))
    (HERE/'reciprocal-qpm.json').write_text(json.dumps(out,indent=2)+'\n')
