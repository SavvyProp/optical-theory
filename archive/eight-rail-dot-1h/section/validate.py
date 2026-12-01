"""Independent analytic, finite-difference, spectral convergence, and units checks."""
from dataclasses import replace
import json

import numpy as np
from scipy.linalg import expm
from scipy.integrate import quad

from bus import (HERE, CARDS, E_PH, F, PITCH, Config, Propagator, simulate,
                 response, mismatch, to_spectrum, to_time)
from calibrate import adjoint
from finite import Window, simulate_finite


def validate():
    c=Config(nodes=64,samples=512,groups=3,calls=2)
    k,j=69,44
    card=CARDS[c.material]
    dk=mismatch((j-65.5)*PITCH,(k-65.5)*PITCH,card)
    op=Propagator(c,[dk])
    sx=(j-66)%c.samples; ix=(k-66)%c.samples; px=(j+k-132)%c.samples
    s=np.zeros((1,1,c.samples),complex);i=s.copy();p=s.copy()
    small=1e-5; p0=.93j
    s[0,0,sx]=small
    p[0,0,px]=p0
    _,actual,_=op.run(s,i,p)
    rec=np.zeros_like(s);rec[0,0,ix]=1
    ds,di,nsp=adjoint(op,p[0],rec,loss_noise=True)
    adj=ds[0,0,sx]
    forward=actual[0,0,ix]/small
    adjerr=abs(adj-forward)
    # Independent two-mode matrix exponential with distributed signal absorption
    # and exponentially attenuating pump (circularly symmetric; remove p phase).
    # Solve the z-evolution rather than using the split-step weights.
    from scipy.integrate import solve_ivp
    coupling=np.sqrt(card['eta_norm_sfg_w_inv_cm2']/(4/PITCH))/10
    af=op.loss
    def derivative(z,t):
        a=np.array([[-af[0],coupling*abs(p0)*np.exp(-af[2]*z)],
                    [coupling*abs(p0)*np.exp(-af[2]*z),-af[1]]])
        transfer=t[:4].reshape(2,2)
        # ordinarily ordered coherent-input photon covariance in doubled
        # (s†,i), with signal input commutator and replenished signal loss port.
        noise=t[4:].reshape(2,2)
        return np.r_[(a@transfer).ravel(), (a@noise+noise@a.T+np.diag([2*af[0],0.])).ravel()]
    ivp=solve_ivp(derivative,[0,c.length_mm],np.r_[np.eye(2).ravel(),[1,0,0,0]],rtol=1e-10,atol=1e-12)
    mono=ivp.y[:,-1]
    # Default phase convention removes linear phases at the output; only the
    # complex phase of the pump amplitude remains at exact matching.
    monoerr=abs(abs(forward)-mono[2]);nerr=abs(nsp[0,0,0].real-mono[-1])
    if adjerr>5e-7 or monoerr>5e-6 or nerr>1e-6:raise ValueError((adjerr,monoerr,nerr))
    # Numerically compare a bank of arbitrary input teeth and both receiving
    # modes to the exact real-adjoint pairing, without using the row compiler.
    rng=np.random.default_rng(773)
    random_pump=np.zeros_like(s);random_pump[...,np.arange(132)-66]=(rng.normal(size=132)+1j*rng.normal(size=132))*.05
    random_input=lambda:(rng.normal(size=s.shape)+1j*rng.normal(size=s.shape))*1e-9
    random_receive=lambda:rng.normal(size=s.shape)+1j*rng.normal(size=s.shape)
    s1=random_input();i1=random_input();ri=random_receive()
    _,o,_=op.run(s1,i1,random_pump)
    ds,di=adjoint(op,random_pump[0],ri)
    err=abs(np.real(np.vdot(ri,o)-np.vdot(ds,s1)-np.vdot(di,i1)))/abs(np.real(np.vdot(ri,o)))
    if err>1e-5:raise ValueError(err)
    # Equal-width native impulses, stack two independently calibrated
    # rectangular-window settings and verify quadrature/grid convergence.
    trials=[]
    for samples,nodes in ((512,28),(512,44),(768,56),(1024,72)):
        cc=replace(c,rows=1,length_mm=9,gain_db=50,nodes=nodes)
        win=Window(per_word=samples,calibration_iterations=2)
        r=simulate_finite(cc,win)
        trials.append(dict(samples=samples,nodes=nodes,rms=r['relative_finite_word_field_rms'],
                           supplied=r['supplied_weight_fj_mac'],peak=r['pump_peak_W']))
    high=trials[-1]; check=trials[1]
    if abs(high['rms']-check['rms'])>.0015 or abs(high['supplied']/check['supplied']-1)>.01:
        raise ValueError(trials)
    return dict(mono_attenuating_exact=mono.tolist(),absolute_forward_adjoint_error=adjerr,
                exact_complex_gain_error=monoerr, distributed_spontaneous_photon_absolute_error=nerr,
                random_bogoliubov_adjoint_relative_error=err,nonlinear_convergence=trials)


if __name__=="__main__":
    out=validate();(HERE/"validation.json").write_text(json.dumps(out,indent=2)+'\n');print(out)
