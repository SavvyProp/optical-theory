"""Bright four-wave packet exchange on an optimistic single Schmidt pair per mode.

Orthogonal singular modes commute. Every retrieval/deposition sees a fresh
ancillary mode with its programmed pair of FWM control pulses. Keeping just a
single pair grants ideal spectral selectivity and ignores pump-induced chirp.
"""
from math import pi, sqrt
from pathlib import Path

import numpy as np
from bs_modes import BRIGHTNESS, PHOTON_FJ, targets, relative, record
from checkpoints import estimate


def rotate(incident, target, anc, theta, bias, pi2, steps):
    # Fields are normalized to sqrt(single pump photons for matched pi/2).
    # The two pumps exchange one photon per net frequency-converted photon.
    # Their photon product is chosen before seeing a vector, and fixes theta.
    anchor=pi2*1000/(2*PHOTON_FJ)
    scale=theta/(pi/2)
    diff=bias/anchor
    p2=.5*(np.hypot(diff,2*scale)+diff)
    q2=np.divide(scale**2,p2,out=np.zeros_like(scale),where=p2>0)
    shape=incident.shape
    phase=np.divide(incident,abs(incident),out=np.ones_like(incident),where=abs(incident)>0)
    s=abs(incident)*np.sqrt(BRIGHTNESS/anchor)
    a=np.zeros_like(s) if anc is None else anc*np.sqrt(BRIGHTNESS/anchor)
    # All single-mode test interactions start with an empty target and real
    # pumps. The global complex input phase is recovered at output.
    if target is not None and np.any(target):
        raise ValueError("Occupied target modes require a complex four-field integrator.")
    p=np.broadcast_to(np.sqrt(p2),shape).copy(); q=np.broadcast_to(np.sqrt(q2),shape).copy()
    state=np.stack((s,a,p,q))
    h=pi/(2*steps)
    def rate(z):
        s,a,p,q=z
        return np.stack((-a*p*q,s*p*q,-s*a*q,s*a*p))
    for _ in range(steps):
        k1=rate(state); k2=rate(state+.5*h*k1)
        k3=rate(state+.5*h*k2); k4=rate(state+h*k3)
        state+=h*(k1+2*k2+2*k3+k4)/6
    rs,ra,rp,rq=state
    ss=s**2
    denom=np.maximum(1.,ss+p2+q2)
    mismatch=np.max((abs(rs**2+ra**2-ss)+abs(rp**2+ra**2-p2)+abs(rq**2-ra**2-q2))/denom)
    if not np.isfinite(mismatch) or mismatch>2.e-5:
        if steps<256: return rotate(incident,target,anc,theta,bias,pi2,steps*2)
        raise ArithmeticError(f"pump/signal Manley-Rowe residual {mismatch}")
    # A pumped control that gets stimulated receives no recycling credit.
    # This scalar-mode abstraction gives only a best-case matched recovery;
    # no programmable pump spectrum is propagated to a subsequent vector.
    exhausted=np.maximum(0.,p2-rp**2)*anchor*PHOTON_FJ/1000
    energ=(p2+q2)*anchor*PHOTON_FJ/1000
    return (rs*np.sqrt(anchor/BRIGHTNESS)*phase, ra*np.sqrt(anchor/BRIGHTNESS)*phase,
            energ,np.mean(exhausted,axis=0),float(mismatch))


def physical_inputs(w, seed):
    rng=np.random.default_rng(seed)
    n=len(w)
    _,_,v=np.linalg.svd(w)
    random=rng.uniform(-sqrt(3),sqrt(3),(8,n))
    aligned=sqrt(3)*np.sign(v[[0,n//2,-1]])
    iid=(rng.uniform(-sqrt(3),sqrt(3),(3,n))+1j*rng.uniform(-sqrt(3),sqrt(3),(3,n)))/sqrt(2)
    return np.vstack((random,aligned,iid)),8,11


def setup(w,stride):
    u,s,vh=np.linalg.svd(w)
    n=len(w)
    # Least means first in time for a smaller gain-rail bill; the largest
    # singular component has the shortest remaining output wait.
    u,s,vh=u[:,::-1],s[::-1],vh[::-1,:]
    norm=max(s[-1],1e-300)
    coef=s/norm
    tx=np.ones(n); ty=np.ones(n); running=1.; scale_y=1.
    q=10**(-.4/10)
    # All loops are periodically lifted back to native signal brightness.
    # The per-mode output attenuation after deposition equals inverse local
    # input attenuation times the common final loss.
    for i in range(n):
        tx[i]=running
        if i+1!=n:
            running*=q
            if (i+1)%stride==0:
                running=1.
    power_final=running
    ty=power_final/tx
    return u,vh,coef,tx,ty,norm/sqrt(power_final)


def process(w,x,stride=16,pi2=1.,bias_factor=0.,bias_type="isotropic",angles=None, steps=24):
    u,vh,coeff,tx,ty,amp=setup(w,stride)
    dense=x@vh.T*np.sqrt(tx)
    load=tx if bias_type=="isotropic" else 3*tx*(np.abs(vh).sum(axis=1)**2)
    drive_angles=np.full(len(w),pi/2) if angles is None else angles[0]
    phi=np.arcsin(np.clip(coeff,0,1)) if angles is None else angles[1]
    _,z,pe1,dep1,mr1=rotate(dense,None,None,drive_angles,load*BRIGHTNESS*bias_factor,pi2,steps)
    _,y,pe2,dep2,mr2=rotate(z,None,None,phi,load*coeff**2*BRIGHTNESS*bias_factor,pi2,steps)
    emitted=(y*np.sqrt(ty))@u.T*amp
    return emitted,dict(in_guide_pump_pj=float(sum(pe1+pe2)), in_guide_depleted_pj_by_vector=float(sum(dep1+dep2)),
                        mean_pump_depletion_fraction=float(sum(dep1+dep2)/sum(pe1+pe2)),
                        mr_conservation_residual=max(mr1,mr2),terminal_gain_db=float(20*np.log10(amp)))


def screen(n,seed=26112603,pi2=1.,stride=16,bias_factor=0.,bias_type="isotropic",steps=24):
    w,b=targets(n,seed); x,ir,ia=physical_inputs(w,seed+2*n)
    y,e=process(w,x,stride,pi2,bias_factor,bias_type,steps=steps)
    z,f=process(b,y,stride,pi2,bias_factor,bias_type,steps=steps)
    one=x@w.T; two=one@b.T
    nominal=estimate(w,stride,pi2,split_scale=False,order="ascending")
    amp_fj=nominal["partial_fresh_fj_mac"]-nominal["pump_wall_fj_mac"]
    fresh=1000*e["in_guide_pump_pj"]/(.25*n*n)
    usable=1-e["mean_pump_depletion_fraction"]
    return dict(width=n,pi2_pj=pi2,stride=stride,bias_factor=bias_factor,bias_type=bias_type,
                first_dense_deterministic=relative(y[:ir],one[:ir]),
                pair_dense_deterministic=relative(z[:ir],two[:ir]),
                pair_complex_deterministic=relative(z[ia:],two[ia:]),
                first_aligned_deterministic=relative(y[ir:ia],one[ir:ia]),
                pair_aligned_deterministic=relative(z[ir:ia],two[ir:ia]),
                gain_db_station_max=nominal["gain_db_worst"],
                partial_fresh_fj_mac=fresh+amp_fj,
                partial_resident17_fj_mac_scalar_recovery=fresh*(1+16*(1-usable*10**(-.8/10)))/17+amp_fj,
                layers=[e,f], amplifier_energy_weak_fj_mac=amp_fj,
                pair_gain_check=bool(nominal['gain_db_worst']<=20 and max(e['terminal_gain_db'],f['terminal_gain_db'])<=20))


def round_three():
    table=[screen(n,pi2=pi2,bias_factor=bias,bias_type=t) for n in (8,32,64,128)
           for pi2 in (.1,.3,1.,3.) for t,bias in (('isotropic',0.),('isotropic',1.),('aligned',1.))]
    record(3,parent=2,name="Population-imbalanced reference for Bragg-scattering singular trips",
           hypothesis="At fixed programmable BS coupling, increase photons in the pump depleted by each exchange and lower the stimulated reference inversely. Choose the initial population bias according to a mode's isotropic or worst aligned signal bound.",
           construction="Program p,q so p*q sets a given pulse area and p²−q² equals the expected extracted photons. For each of 2N compiler slots propagate all four real mode magnitudes through their coupled-wave equations and restore arbitrary complex input phase. Steps on both rails every 16 positions; same native-grid light into an independent second stage.",
           falsifier="Ideal pulse-area field transfer with a depleted control must survive random and legally aligned signed inputs; successive scalar projections in the previous linear program must reproduce the complete native field at compatible gain. Reject underloaded strong-control assumptions when Manley-Rowe conservation or aligned field error fails.",
           scope="Optimistically single programmable Schmidt pair with no parasitic Kerr phase. Pi/2 pump energy is a device sensitivity at 40ps, not an experimental transfer anchor. Absolute energies omit bias, cold encoding, residual shaping errors, loading and phase lock. Noise outside the earlier phase-insensitive checkpoint covariance is not included.",
           resident="17 independent columns of W×X: sum residual (max unit energy minus net photons exchanged, no credit for amplified pump) and 0.8 dB compatible return/column. Both shaped and fixed beam must remain in original mode, which this scalar solver assumes. A changed W requires fresh programmed pulses; time-skipped 4360-lap retrieval tends to fresh.",
           sources=["https://doi.org/10.1103/PhysRevA.91.012323","models/mvm_scaling_comparison.py"],
           tested=table)
if __name__=='__main__': round_three()
