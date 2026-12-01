"""Loaded six-field test for the dark-auxiliary Fourier-coded FWM accumulator.

The six-mode Hamiltonian and sign-management schedule follow the archived
kerr_qnd.py. The input topology, mask compiler, logical invariant, accumulating
delays, input guard, scattering noise and source ledgers correspond to this
candidate. Time samples cover a periodic 40 ps work window; its finite-guard
test is in dark_auxiliary_fwm.py. This is not a measured device model.
"""

import argparse
import json
import time
from pathlib import Path
import sys
import numpy as np
from scipy import fft

from dark_auxiliary_fwm import HERE, ROOT, floorplan, mask_program, relative

sys.path.insert(0, str(ROOT / "results/multiplier-3h/semantic/hankel"))
from balanced_bs import coupling
from subvisits import HNU_DATA

HNU_PJ = HNU_DATA / 1000.
PORT_PHOTONS = 60000.
PORT_PJ = HNU_PJ*PORT_PHOTONS


def gaussian(rng, shape, variance):
    return (rng.normal(size=shape) + 1j*rng.normal(size=shape))*np.sqrt(variance/2)


def projection_db(y, target):
    proj = np.sum(y*target.conj(),axis=1) / np.sum(abs(target)**2,axis=1)
    return 20*np.log10(np.abs(proj))


def run_stage(w, x, a, seed, *, amp_trim_db=0., inject_input_noise=False):
    n = len(w)
    nt = a.pad*n
    samples = len(x)
    rng = np.random.default_rng(seed)
    mode = np.rint(fft.fftfreq(nt)*nt).astype(int)
    native = (np.arange(n)-n//2)%nt
    pump_idx = np.arange(1-n,n)%nt
    index_offset = n-1-2*(n//2)
    phase_offset = np.exp(2j*np.pi*index_offset*np.arange(nt)/nt)
    delay_A = np.exp(2j*np.pi*(mode+n//2)/n)
    delay_V = delay_A*np.exp(-2j*np.pi*(n-1)/n)
    scale = np.sqrt(PORT_PJ*a.bright)
    alpha, beta = coupling(a.pitch, 1.)  # archived 21.2 mm effective nonlinear calibration
    program = mask_program(w,9)
    pump_source = .25
    reference_source = .4
    # All powers in pJ per comb packet. Return refill includes its exact
    # central-mode depletion. Returned and freshly delivered tones have
    # different optimal incident energies at identical target coupling.
    rt = .99*10**(-a.reference_db/10) if a.returned else 0.
    prefactor_p = np.sum(abs(program)**2)/(alpha**2*pump_source)
    prefactor_r = (1+(n-1)*(1-rt))*(1+(alpha/beta)**2)/reference_source
    energy_r = a.rf*np.sqrt(prefactor_p/prefactor_r)
    energy_s = (alpha/beta)**2*energy_r
    r_level, s_level = np.sqrt(energy_r), np.sqrt(energy_s)
    returned_r = np.zeros(samples,complex)
    returned_s = np.zeros(samples,complex)
    q = np.zeros((samples,nt),complex)
    q[:,native] = x*scale
    v, b = np.zeros_like(q), np.zeros_like(q)
    if a.noise:
        v[:] = gaussian(rng, v.shape, .5*HNU_PJ)
        b[:] = gaussian(rng, b.shape, .5*HNU_PJ)
        # Incoming bright coherent data noise belongs to the first stage.
        # Passive attenuation couples other vacuum into its internal mode.
        q += gaussian(rng,q.shape,.5*HNU_PJ*(1 if inject_input_noise else 1-a.bright))
    loss = 10**(-a.loss_db/10)
    interface_loss = 1-10**(-a.interface_db/10) if a.managed else 0.
    active_db = a.guide_db + (2*a.interface_db if a.managed else 0.)
    if active_db>a.loss_db:
        raise ValueError("Total signal loss must cover signed interfaces and guide attenuation")
    active_transmission = 10**(-active_db/10)
    return_transmission=loss/active_transmission
    consumed = dict(program=0.,reference=0.,inline_signal_gain=0.)
    invariant_excursion = 0.
    pump_outside = 0.
    peak = 0.
    total_steps = 0
    guard_fraction = (n-1)/n
    for visit, h in enumerate(program):
        p = np.zeros_like(q)
        p0=h/(alpha*r_level)
        p[:,pump_idx]=p0
        consumed["program"] += float(np.sum(abs(p0)**2))/pump_source
        consumed["reference"] += float(np.mean(np.maximum(0., energy_r-rt*abs(returned_r)**2)
                                              +np.maximum(0., energy_s-rt*abs(returned_s)**2)))/reference_source
        r = np.ones_like(q)*r_level
        s = np.ones_like(q)*s_level
        if a.pump_noise:
            p+=gaussian(rng,p.shape,.5*HNU_PJ)
            r+=fft.ifft(gaussian(rng,r.shape,.5*HNU_PJ))*nt
            s+=fft.ifft(gaussian(rng,s.shape,.5*HNU_PJ))*nt
        # Refills assume scalar per-visit phase control. No waveform control
        # of individual reference teeth; every generated sideband is discarded.
        fields = np.stack((fft.ifft(q)*nt,fft.ifft(v)*nt,fft.ifft(b)*nt,fft.ifft(p)*nt,r,s))
        def power(state):
            return np.mean(np.sum(abs(state)**2,axis=0),axis=1)
        start_power = power(fields)
        steps = max(a.min_steps,int(np.ceil(a.accuracy*alpha*np.max(np.sum(abs(fields)**2,axis=0))*(.4+a.kerr))))
        steps = int(np.ceil(steps/4))*4
        total_steps += steps
        step = 1/steps
        half_propagation=10**(-a.guide_db/(40*steps))
        for i in range(steps):
            inverted = a.managed and steps//4 <= i < 3*steps//4
            kerr = .5*alpha*a.kerr*(-(1+a.kerr_imbalance) if inverted else 1.)
            def deriv(y):
                A,V,B,P,R,S = y
                G = alpha*P*R.conj()
                F = beta*(1+a.mismatch)*P*S*phase_offset
                cb = A.conj()*B
                cv = V*B
                out = np.stack((-G.conj()*B,F*B.conj(),G*A+F*V.conj(),
                                -alpha*R*cb-beta*(1+a.mismatch)*S.conj()*cv*phase_offset.conj(),
                                alpha*P*cb.conj(),-beta*(1+a.mismatch)*P.conj()*cv*phase_offset.conj()))
                if kerr:
                    energy=abs(y)**2
                    out+=1j*kerr*(2*energy.sum(axis=0)-energy)*y
                return out
            fields*=half_propagation
            k1=deriv(fields)
            k2=deriv(fields+step*k1/2)
            k3=deriv(fields+step*k2/2)
            k4=deriv(fields+step*k3)
            fields+=step*(k1+2*k2+2*k3+k4)/6
            fields*=half_propagation
            if interface_loss and i+1 in (steps//4,3*steps//4):
                fields*=np.sqrt(1-interface_loss)
        if not a.noise:
            ideal_power=start_power*active_transmission
            invariant_excursion=max(invariant_excursion,float(np.max(abs(power(fields)-ideal_power)/start_power)))
        q,v,b,p,r,s=(fft.fft(fields,axis=-1)/nt)
        returned_r=r[:,0]
        returned_s=s[:,0]
        pump_outside=max(pump_outside,float(np.max(1-np.sum(abs(p[:,pump_idx])**2,axis=1)/np.sum(abs(p)**2,axis=1))))
        peak=max(peak,float(np.max(np.sum(abs(b[:,native])**2,axis=1))))
        if visit+1<n:
            # A/V may contain backaction outside the native band. One
            # common optical timing reference advances both including those modes.
            q *= delay_A
            v *= delay_V
            # The guaranteed guard is close to a full second copy. Charge full
            # guard power on each A,V rail, a conservative upper bookkeeping estimate.
            power_needed=np.mean(np.sum((1+guard_fraction)*(abs(q)**2+abs(v)**2)+abs(b)**2,axis=1))
            consumed["inline_signal_gain"]+=(1/loss-1)*return_transmission*power_needed/.121
            # One inline amplifier on each signal rail restores the whole
            # guide, signed-interface and return-path attenuation.
            q/=np.sqrt(active_transmission)
            v/=np.sqrt(active_transmission)
            b/=np.sqrt(active_transmission)
            if a.noise:
                for rail in (q,v,b):
                    rail+=gaussian(rng,rail.shape,HNU_PJ*(1/loss-1))
    untrimmed = b[:,native]/scale
    # Finite saturation reproduces the uniform native field scale to the
    # tolerance actually achieved on every independent input below.
    g0 = min(10**(a.gain_cap_db/10),10**(amp_trim_db/10)/a.bright)
    signal_energy=np.sum(abs(b[:,native])**2,axis=1)
    g = g0/(1+(g0-1)*signal_energy/a.sat_pj)
    delivered=untrimmed*np.sqrt(a.bright*g[:,None])
    consumed["terminal_native_gain"]=float(np.mean((g-1)*signal_energy))/.121
    if a.noise:
        delivered+=gaussian(rng,delivered.shape,HNU_PJ*np.maximum(g[:,None]-1,0.)/PORT_PJ)
    output_scale = 1000/n**2
    weak_target = x@w.T
    return delivered,dict(core_fj_mac=float(sum(consumed.values())*output_scale),
        rails_fj_mac={k:float(v*output_scale) for k,v in consumed.items()},
        signal_error=relative(delivered,weak_target), min_sampled_gain_db=min(projection_db(delivered,weak_target)),
        projected_gain_db=projection_db(delivered,weak_target).tolist(),
        max_cold_reference_pj=max(energy_r,energy_s),peak_native_internal_pj=peak,
        max_program_energy_fraction_outside_source_band=pump_outside,
        photon_invariant_max_numerical_error=invariant_excursion if not a.noise else None,
        fft_grid_bins=nt, integration_RK4_steps_all_visits=total_steps)


def matrices(n, seed):
    r=np.random.default_rng(seed)
    ws = r.normal(size=(2,n,n))
    return ws/np.linalg.norm(ws,axis=2,keepdims=True)


def input_set(rng, count, n, complex_data):
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(count,n))
    if complex_data:
        x=(x+1j*rng.uniform(-np.sqrt(3),np.sqrt(3),(count,n)))/np.sqrt(2)
    return x


def case(a):
    start = time.monotonic()
    n = a.width
    w1,w2 = matrices(n,a.seed)
    rng = np.random.default_rng(a.seed+23)
    x = input_set(rng,a.inputs,n,a.complex)
    margins = [a.trim_db]*2
    if a.calibrate:
        cal=input_set(np.random.default_rng(a.seed+527),a.calibrate,n,a.complex)
        # Use disjoint inputs to choose the median projected-gain offset.
        for index,w in enumerate((w1,w2)):
            yc,_=run_stage(w,cal,a,a.seed+331+index)
            margins[index]-=float(np.median(projection_db(yc,cal@w.T)))
    y,a1=run_stage(w1,x,a,a.seed+717,amp_trim_db=margins[0],inject_input_noise=True)
    z,a2=run_stage(w2,y,a,a.seed+833,amp_trim_db=margins[1])
    target=x@w1.T@w2.T
    row=dict(width=n, native_two_stage_field_rms=relative(z,target),
             worst_sampled_local_gain_db=min(a1["min_sampled_gain_db"],a2["min_sampled_gain_db"]),
             stage_core_fj_mac=[a1["core_fj_mac"],a2["core_fj_mac"]],
             real_useful_mac_per_stage=n*n, initial_signal_pj_per_tooth=PORT_PJ,
             gain_trims_db=margins, stage_ledgers=[a1,a2], elapsed_s=time.monotonic()-start,
             assumptions={k:v for k,v in vars(a).items() if k!="save"},
             footprint=floorplan(n,a.pitch,a.returned,signal_loss_db=a.loss_db))
    return row


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--width",type=int,default=32)
    p.add_argument("--pitch",type=float,default=25.)
    p.add_argument("--bright",type=float,default=.08)
    p.add_argument("--rf",type=float,default=.7)
    p.add_argument("--returned",action="store_true")
    p.add_argument("--reference-db",type=float,default=.8)
    p.add_argument("--loss-db",type=float,default=.5)
    p.add_argument("--guide-db",type=float,default=0.,
                   help="Portion of total signal loss distributed across all six fields in the guide.")
    p.add_argument("--noise",action="store_true")
    p.add_argument("--pump-noise",action="store_true")
    p.add_argument("--kerr",type=float,default=1.)
    p.add_argument("--managed",action="store_true")
    p.add_argument("--kerr-imbalance",type=float,default=.01)
    p.add_argument("--mismatch",type=float,default=.003)
    p.add_argument("--pad",type=int,default=4)
    p.add_argument("--accuracy",type=float,default=7.)
    p.add_argument("--interface-db",type=float,default=.03)
    p.add_argument("--min-steps",type=int,default=4)
    p.add_argument("--inputs",type=int,default=3)
    p.add_argument("--calibrate",type=int,default=0)
    p.add_argument("--complex",action="store_true")
    p.add_argument("--trim-db",type=float,default=0.)
    p.add_argument("--gain-cap-db",type=float,default=30.)
    p.add_argument("--sat-pj",type=float,default=30.)
    p.add_argument("--seed",type=int,default=261127)
    p.add_argument("--save",type=Path,required=True)
    a=p.parse_args()
    row=case(a)
    a.save.write_text(json.dumps(row,indent=2,allow_nan=False)+"\n")
    print(a.width,round(row["native_two_stage_field_rms"],5),round(row["worst_sampled_local_gain_db"],4),
          np.round(row["stage_core_fj_mac"],2),round(row["elapsed_s"],1))
