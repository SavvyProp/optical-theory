"""Numerically test local independent complex coefficient control with finite optical physics."""
from dataclasses import replace,asdict
import math,time
import numpy as np
from ring import Ring,native_weights

def search(c,seed,delta=2e-5,quadratures=2):
    # At a specified, finite dense pump setting take the derivative of the
    # *physical* transfer seen by infinitesimal real-valued basis inputs.
    c=replace(c,vacuum=False,noise=False,lap_jitter=0.,ret_jitter=0.,delay_jitter_fs=0.,facet_jitter=0.,model_fit='none')
    r=Ring(c,seed);rng=np.random.default_rng(seed+39);n=r.n
    if n>32:raise ValueError('Full electronic finite differences are restricted to small shape audits')
    eps=1e-4;X=np.eye(n)*eps;enc=r.encode(X)
    w=native_weights(rng,n,'dense').astype(complex)
    def transfer(program):
        r.program(program);raw,_,_=r.flow(enc,rng,training=True)
        field=r.advance(raw*math.sqrt(r.gain),r.out_filter)
        return r.decode(field).T/eps
    ref=transfer(w);J=np.empty((2*n*n,quadratures*n*n),np.float64)
    t=time.time()
    for q in range(quadratures):
        for j in range(n*n):
            h=np.zeros((n,n),complex);h.flat[j]=delta*(1 if q==0 else 1j)
            y=(transfer(w+h)-ref)/delta
            J[:,q*n*n+j]=np.r_[y.real.ravel(),y.imag.ravel()]
    vals=np.linalg.svd(J,compute_uv=False);threshold=vals[0]*1e-7
    return dict(config=asdict(c),n=n,program_quadratures=quadratures,target_observed_quadratures=2,
                input_signal_amplitude=eps,coefficient_step=delta,measured_rank=int(np.sum(vals>threshold)),
                full_rank_target=min(J.shape),smallest_singular=float(vals[-1]),largest_singular=float(vals[0]),
                spectral_condition=float(vals[0]/vals[-1]),reference_complex_coefficient_rms_error=float(np.linalg.norm(ref-w)/np.linalg.norm(w)),
                jacobian_shape=list(J.shape),seconds_local=time.time()-t)
