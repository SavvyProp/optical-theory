"""Distributed gain and mode-covariance budget for the singular-mode BS-FWM pair.

In the orthogonal SVD basis all operations except mode errors are diagonal,
so costs and spontaneous-noise propagation can be tracked one mode at a time.
"""
from math import pi

import numpy as np
from bs_modes import BRIGHTNESS, PHOTON_FJ, relative, targets, record

Q = 10**(-.4/10)
FJ_TO_OPTICAL = BRIGHTNESS*PHOTON_FJ
EFF = .121
GMAX=100.


def estimate(w, stride, pi2=1., hop_db=.4, terminal_gain_db=20., split_scale=True, order="ascending", input_t=1., output_t=1.):
    u, s, vh = np.linalg.svd(w)
    n=len(s)
    if s[0]==0.:
        return dict(width=n, visits=0, nonzero_rank=0, zero_pass=True, aggregate_pump_pj=0.,
                    partial_fresh_fj_mac=0., partial_resident17_fj_mac=0., covariance=np.zeros((n,n)),
                    operator=np.zeros_like(w), suitable_gain=True, single_signed_noise_rms=0.,
                    max_total_input_optical_pj=0., programmed_controls=0)
    # Stable sorted spectrum: place large singular components first/last to trade
    # attenuation and noise. Detect exact zeros using tiny singular tolerance.
    order_idx=(np.arange(n)[::-1] if order=="ascending" else np.arange(n))
    vals=s[order_idx]
    v=vh[order_idx]
    out=u[:,order_idx]
    q=10**(-hop_db/10)
    a=vals/s[0]
    sigx=np.full(n,input_t); sigy=np.zeros(n)
    vx=np.zeros(n); vy=np.zeros(n)
    checkpoint_indices=list(range(stride,n,stride))
    # Distribute large matrix gain over available stations and the final native amp.
    common_extra=(max(1.,s[0]**2)**(1/(len(checkpoint_indices)+1)) if split_scale else 1.)
    extra_applied=1.
    power_since=1.; amp_fj=0.; pump_phase=0.; max_gain=1.; max_signal=0.
    data_in_matched=[]; extracted=[]; peak_extra=[]
    for j in range(n):
        local_input=sigx[j]
        matched_before=local_input*FJ_TO_OPTICAL
        # A full BS exchange consumes one control photon for each photon
        # removed from the signal rail; take the depletion at this slot's plane.
        extracted.append(matched_before/1000)
        # Worst independent signed coordinates in [-sqrt(3),sqrt(3)].
        peak_extra.append(3*(np.sum(np.abs(v[j]))**2)*matched_before/1000)
        data_in_matched.append(local_input)
        sigy[j]=a[j]**2*sigx[j]
        sigx[j]=0.
        vy[j]=(1-a[j]**2)*vy[j]+a[j]**2*vx[j]
        vx[j]=0.
        pump_phase+=1+np.arcsin(np.clip(a[j],0,1))/(pi/2)
        if j+1!=n:
            sigx*=q; sigy*=q; vx*=q; vy*=q
            power_since*=q
        if j+1 in checkpoint_indices:
            g=common_extra/power_since
            max_gain=max(max_gain,g)
            # Each checkpoint has distinct linear gain on data and accumulating
            # output paths. Both are modelled even if only a few modes are filled.
            amp_fj+=(g-1)*(np.sum(sigx)+np.sum(sigy))*FJ_TO_OPTICAL/EFF
            sigx*=g; sigy*=g
            vx=g*vx+(g-1)/(2*BRIGHTNESS)
            vy=g*vy+(g-1)/(2*BRIGHTNESS)
            extra_applied*=common_extra
            max_signal=max(max_signal,(sigx+sigy).sum()*FJ_TO_OPTICAL/1000)
            power_since=1.
    sigy*=output_t; vy*=output_t
    final=s[0]**2/(power_since*extra_applied*input_t*output_t)
    max_gain=max(max_gain,final)
    amp_fj+=max(0.,final-1)*np.sum(sigy)*FJ_TO_OPTICAL/EFF
    sigy*=final; vy=final*vy+max(0.,final-1)/(2*BRIGHTNESS)
    op=(out*np.sqrt(sigy))@v
    pump=pi2*pump_phase
    cost_fresh=1000*pump/.25 # fJ/vector
    ret=.99*10**(-.8/10)
    cost_resident=cost_fresh*(1+16*(1-ret))/17
    return dict(width=n, visits=2*n, programmed_controls=2*n, nonzero_rank=int(np.sum(vals>1e-12*s[0])),
                stride=int(stride), order=order, gain_db_worst=float(10*np.log10(max_gain)),
                suitable_gain=bool(10*np.log10(max_gain)<=terminal_gain_db+1e-10),
                signal_restoration_amplifiers_per_core=2 if checkpoint_indices else 1,
                restoration_events_per_vector=2*len(checkpoint_indices)+1,
                total_return_boundaries=n-1, gain_checkpoints=len(checkpoint_indices),
                single_signed_noise_rms=float(np.sqrt(np.mean(vy))),
                aggregate_pump_pj=pump, assumed_pi2_pj=pi2, pump_wall_fj_mac=cost_fresh/n**2,
                input_control_mean_net_depletion_fraction=float(np.mean(extracted)/(pi2/2)),
                input_control_max_aligned_required_fraction=float(max(peak_extra)/(pi2/2)),
                max_internal_data_and_output_pj_isotropic=float(max_signal),
                partial_fresh_fj_mac=(cost_fresh+amp_fj)/n**2, partial_resident17_fj_mac=(cost_resident+amp_fj)/n**2,
                ideal_operator_error=relative(op,w), covariance=(out*vy)@out.T, operator=op)


def screen(n,seed,pi2=1.):
    w,w2=targets(n,seed)
    rows=[]
    for stride in sorted({1,2,4,8,12,16,24,32,n}):
        if stride>n: continue
        for scale in (False,True):
            for order in ("ascending","descending"):
                a=estimate(w,stride,pi2,split_scale=scale,order=order)
                b=estimate(w2,stride,pi2,split_scale=scale,order=order)
                ca=a.pop('covariance'); cb=b.pop('covariance')
                op1=a.pop('operator');op2=b.pop('operator')
                noise=float(np.sqrt(np.trace(op2@ca@op2.T+cb)/np.linalg.norm(w2@w,'fro')**2))
                rows.append(dict(**a, pair_signed_noise_rms=noise, pair_complex_noise_rms=np.sqrt(2)*noise,
                                 pair_operator_error=relative(op2@op1,w2@w), distributed_matrix_gain=scale,
                                 meets_pair_noise_gain=bool(.1>=np.sqrt(2)*noise and a['suitable_gain'] and b['suitable_gain'])))
    return rows


def round_two():
    dims=[4,8,16,24,32,48,64,96,128]
    table=[]
    for n in dims:
        rows=screen(n,26112603)
        feasible=[r for r in rows if r['meets_pair_noise_gain']]
        chosen=min(feasible,key=lambda r:r['partial_fresh_fj_mac']) if feasible else min(rows,key=lambda r:r['pair_complex_noise_rms'])
        table.append(dict(width=n, searched=len(rows), feasible_gain_pair_amp=len(feasible),
                          chosen=chosen,
                          min_terminal_only_noise=min(r['pair_complex_noise_rms'] for r in rows if r['stride']==n)))
    record(2,parent=1,name="Distributed signal-rail restoration for singular-mode Bragg scattering",
           hypothesis="Checkpoint both native input and accumulating output rails after short runs of singular trips. The required strong mode rotations stay the same while independent added gain noise can be propagated in the orthogonal singular basis.",
           construction="At each stride-L boundary restore data and output rails independently. Distribute the global operator scale across stations or defer it to the terminal amplifier. Compile exactly by SVD and apply the same chronological singular-value ordering to retrieval and deposition.",
           falsifier="Reject any operating point requiring >20 dB at a station or >10% complex-field RMS from amplifier noise alone on a two-matrix cascade; check signed bounded aligned input does not consume more than 100% of any pumped beam's photons.",
           assumptions="Each FWM pi/2 swap costs 1 pJ total delivered balanced pumps at the guide and pulse duration. 0.4 dB inter-slot return loss. Ideal single Schmidt pair, 60k native photons/unit, 25% pump/12.1% coherent-gain efficiency, phase-insensitive quantum-limited excess noise, no compression. Need direct loaded characterization. For 17 W×X columns: one matched .8 dB loop/17 reads, 99% surviving mode, uniform refill. Fixed gain energy additional to replenishment.",
           parts="One input and one output FWM converter per serial core plus two independent switched/retimed gain rails. 2N visits, N programmed pump frequencies + fixed reference; true installed guides depend on throughput including switches and occupied modes.",
           evidence=table,
           outcome="Model checkpoints restore the formal native gain at larger widths; the explicit aligned-load Manley-Rowe test can invalidate a cheap pi/2 assumption even when the AMP-only covariance passes. Joint pump depletion and extraction at arbitrary brightness are next.")
if __name__ == '__main__': round_two()
