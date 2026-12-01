"""First-Born all-address coarse architecture with signal/idler mode leakage.

Mode leakage is represented as a passive, reciprocal two-mode rotation. A fixed
per-site leakage phase, a possible frequency slope, an independent replay drift
and a common loss per return are explicit. Inputs are real signed quadratures.
"""

from itertools import product
import numpy as np
from scipy.linalg import solve, svdvals

from coarse_global import response
from footprint import write


def networks(isolation_db, seed, drift=0., amplitude_drift=0., delay_rms_ps=0.):
    rng=np.random.default_rng(seed)
    other=np.random.default_rng(seed+200)
    phase0=rng.uniform(-np.pi,np.pi,8)
    delay=rng.normal(0,delay_rms_ps,8)/40
    # [-63,126] covers every physical idler q−n for 0 <= q <= 126.
    freqs=np.arange(-63,127)
    gl=10**(-isolation_db/20)
    g=np.clip(gl*(1+other.normal(0,amplitude_drift,8)),0,1)
    phase=phase0 + other.normal(0,drift,8)
    a=g[None,:]*np.exp(1j*(phase[None,:]+2*np.pi*np.outer(freqs-31.5,delay)))
    c=np.sqrt(1-g**2)
    u=np.zeros((len(freqs),16,16),complex)
    ix=np.arange(8)
    u[:,ix,ix]=u[:,ix+8,ix+8]=c
    u[:,ix+8,ix]=a
    u[:,ix,ix+8]=-a.conj()
    return freqs,u


def sensitivities(isolation,seed,lap_db,drift=0.,amplitude_drift=0.,delay_ps=.01):
    freqs,u=networks(isolation,seed,drift,amplitude_drift,delay_ps)
    ix=np.arange(8); native=np.arange(64); ind=native+63
    prop=np.eye(16,dtype=complex);prop[:8,:8]=np.roll(np.eye(8),1,axis=0)
    prop*=10**(-lap_db/20)
    step=prop@u
    hi=response(native,8)
    start=np.vstack([hi,np.zeros_like(hi)]).T
    forwards=[]
    for t in range(8):
        forwards.append(start.copy())
        start=np.einsum('fab,fb->fa',u[ind] if t==7 else step[ind],start)
    ho=response(freqs,8,8,3.5).T
    base=np.sum(start[:,8:]*ho[ind],axis=1)
    back=np.hstack([np.zeros_like(ho),ho])
    backwards=[]
    for t in reversed(range(8)):
        back=np.einsum('fa,fab->fb',back,u if t==7 else step)
        backwards.append(back.copy())
    backwards.reverse()
    mat=[]
    for d in range(127):
        out=d-native
        J=np.zeros((64,8,8),complex)
        for t in range(8):
            v=backwards[t][out+63]
            f=forwards[t]
            group=(ix-t)%8
            J[:,ix,group]=v[:,8:]*f[:,:8].conj()+v[:,:8]*f[:,8:].conj()
        mat.append(J.reshape(64,64))
    return base,mat


def trial(isolation, raw_target_db, lap_db, phase_drift, amplitude_drift, seed):
    native=np.arange(64); gain=10**(raw_target_db/20)
    b,j=sensitivities(isolation,seed,lap_db)
    bb,jj=sensitivities(isolation,seed,lap_db,phase_drift,amplitude_drift)
    rng=np.random.default_rng(seed+145)
    w=rng.normal(size=(64,64))/8
    ideal_norm=gain**2*np.sum(w**2)
    # Single input carrier n has only cold-path leakage to output n.
    ext_error=in_error=pump_energy=0.; worst=1.
    blank_norm=np.sum(abs(b)**2)/ideal_norm
    for d in range(127):
        o=d-native;valid=(o>=0)&(o<64);diag=(o==native)
        target=np.zeros(64,complex)
        target[valid]=gain*w[o[valid],native[valid]]
        pump=solve(j[d],target-diag*b)
        if d%8==0 or d==126:
            s=svdvals(j[d]);worst=max(worst,s[0]/s[-1])
        replay=jj[d]@pump+diag*bb
        in_error+=np.linalg.norm((replay-target)[valid])**2
        ext_error+=np.linalg.norm(replay[~valid])**2
        pump_energy+=np.linalg.norm(pump)**2
    # With equal power losses on both returns and 8 visits, every clean term
    # contains seven field propagations. This normalizes to the same operating
    # point with perfect isolation, the same total W and the same raw gain.
    clean_pump=ideal_norm*10**(lap_db*7/10)
    return dict(isolation_db=isolation,raw_target_db=raw_target_db,lap_db=lap_db,
                drift_rms_rad=phase_drift,drift_relative_amplitude=amplitude_drift,seed=seed,
                cold_native_leakage_over_target_rms=np.sqrt(blank_norm),
                calibrated_pump_vs_perfect_isolation=pump_energy/clean_pump,
                replay_native_rms=np.sqrt(in_error/ideal_norm),
                replay_exterior_rms=np.sqrt(ext_error/ideal_norm),
                sampled_worst_condition=worst)


if __name__=='__main__':
    rows=[trial(iso,raw,loss,phase,amp,seed)
          for iso,raw,loss,(phase,amp),seed in product((20,30,40,60),
                (-20,-25,-30),(.15,1.),((.00,.00),(.02,.02),(.10,.05)),(1,2))]
    write('mode-bleed.csv',rows)
