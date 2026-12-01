"""Compile an exact dense native MVM through the intentionally mixing coarse router.

At every sum frequency q, control all physical (output site, input group)
pump amplitudes. Include every input n in the target equations even when its
physical idler q-n is outside the 64-tooth port. This suppresses pre/post-band
idlers at the common physical output.
"""

import numpy as np
from scipy.linalg import hadamard, solve, svdvals

from crt_fabric import write


def response(f, size, grid_step=1, origin=0, arm_phase=None, arm_amplitude=None,
             relative_delay=None):
    n=np.arange(size)
    if arm_phase is None:arm_phase=np.zeros(size)
    if arm_amplitude is None:arm_amplitude=np.ones(size)
    if relative_delay is None:relative_delay=np.zeros(size)
    # Calibrate absolute carrier phase at the native band's center (31.5),
    # then apply differential group delay errors across the working band.
    h=np.exp(2j*np.pi*np.outer(n,n)/size)
    arg=2j*np.pi*(np.outer(n,(np.asarray(f)-origin)/(size*grid_step))
                 +np.outer(relative_delay,np.asarray(f)-31.5))
    return (h*(np.exp(1j*arm_phase)*arm_amplitude))@np.exp(-arg)/size


def compile_masks(w, *, local_only=False, phase=.0, delay_ps=0., amplitude=0., seed=1):
    b=8; n=64; fr=np.arange(n); p=fr%b
    rng=np.random.default_rng(seed)
    in_args=dict(arm_phase=rng.normal(0,phase,b),arm_amplitude=1+rng.normal(0,amplitude,b),
                 relative_delay=rng.normal(0,delay_ps/40,b))
    out_args=dict(arm_phase=rng.normal(0,phase,b),arm_amplitude=1+rng.normal(0,amplitude,b),
                  relative_delay=rng.normal(0,delay_ps/40,b))
    for arm in (in_args,out_args):
        arm['arm_amplitude']/=max(1.,arm['arm_amplitude'].max())
    hi=response(fr,b,**in_args)
    co=np.zeros((b,b,2*n-1),complex)
    total_outside=total_inside=0.; worst=1.; max_unitarity=0
    for d in range(2*n-1):
        out=d-fr
        ho=response(out,b,8,3.5,**out_args)
        # We use explicit arrays with shape native_input × (site,group).
        system=(ho.T[:,:,None] * hi.T[:,None,:].conj()).reshape(n,n)
        wanted=(out>=0)&(out<n)
        target=np.zeros(n); target[wanted]=w[out[wanted],fr[wanted]]
        if local_only:
            # Original branch i carries a consecutive local 64-tooth pump
            # addressed q=8i+p,...,8i+p+63. This solves only in-band rows.
            hot=(d-(8*np.arange(b)[:,None]+np.arange(b))) 
            active=np.flatnonzero(((hot>=0)&(hot<n)).ravel())
            coeff=np.zeros(n,complex)
            A=system[wanted][:,active]
            coeff[active]=solve(A,target[wanted])
        else:
            A=system; coeff=solve(A,target)
        if phase==delay_ps==amplitude==0:
            max_unitarity=max(max_unitarity,np.linalg.norm(system.conj().T@system-np.eye(n),2))
        s=svdvals(A);worst=max(worst,s[0]/s[-1])
        co[:,:,d]=coeff.reshape(b,b)
        actual=system@coeff
        total_outside+=np.linalg.norm(actual[~wanted])**2
        total_inside+=np.linalg.norm(actual[wanted]-target[wanted])**2
    norm=np.linalg.norm(w)**2
    result=dict(local_masks_only=local_only,phase_rms_rad=phase,delay_rms_ps=delay_ps,
                relative_arm_amplitude_rms=amplitude,seed=seed,
                max_condition=worst,max_unitarity_error=max_unitarity,
                native_operator_rms=np.sqrt(total_inside/norm),
                exterior_raw_common_operator_rms=np.sqrt(total_outside/norm),
                total_pump_over_frobenius_sq=np.linalg.norm(co)**2/norm,
                max_addressed_frequency_count=int(np.max(np.count_nonzero(abs(co)>1.e-10,axis=-1))))
    return co,in_args,out_args,result


def compile_report():
    rng=np.random.default_rng(622)
    rows=[]
    targets={'gaussian':rng.normal(size=(64,64))/8,'hadamard':hadamard(64)/8,
             'one_matrix_unit':np.eye(64)[:,:1]@np.eye(64)[:,:1].T,
             'aligned':np.ones((64,64))/8}
    for name,w in targets.items():
        for local in (False,True):
            for phase,delay,amplitude in ((0,0,0),(.05,.01,.02),(.10,.05,.05),(.2,.15,.10)):
                co,i,o,row=compile_masks(w,local_only=local,phase=phase,delay_ps=delay,
                                          amplitude=amplitude)
                if not local:
                    assert max(row['native_operator_rms'],row['exterior_raw_common_operator_rms'])<1.e-12
                    if phase==delay==amplitude==0:
                        assert abs(row['total_pump_over_frobenius_sq']-1)<1.e-12
                rows.append(dict(matrix=name,**row))
    write('coarse-global-addresses.csv',rows)


if __name__=='__main__':compile_report()
