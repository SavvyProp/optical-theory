"""Deliver a single isolated 41.67 ps native packet through a coherent DFG row bus.

A flat, broad-band polarization arm transports the idler through the intermediate
sections. Only the last stage projects individual output frequencies through a
causal rectangular averaging FIR and crops one native word. The FIR normalization
is unity on an infinite resonant carrier. Its ~T/H amplitude cost on a finite
native word is present and is compensated by the supplied optical drives.
"""
from dataclasses import dataclass, asdict, replace
import json
from pathlib import Path
import time

import numpy as np

from bus import (CARDS, F, RAILS, WIDTH, PITCH, E_PH, Config, Propagator,
                 rng_fields, construction, select, to_spectrum, to_time, powers)


@dataclass(frozen=True)
class Window:
    periods: int = 5
    per_word: int = 512
    average_words: float = 2.25
    release_start_words: float = 1.10
    data_edge_samples: int = 0
    pump_extension_words: float = 0.
    pump_tail_words: float = 0.
    physical_input_sorter: bool = False
    registration_words: float = 0.
    input_delay_ps: float = 0.
    pulse_train_words: int = 1
    # Supply one full native waveform and H/T times its weak programmed weight
    # field to recover the desired fixed output gain. Other compensation splits
    # can be modeled with the gain/brightness parameters in Config.
    pump_compensation: float | None = None
    middle_band_ghz: float | None = None
    calibration_iterations: int = 0
    calibration_relaxation: float = .85
    residual_qpm_rad_per_mm: float = 0.
    preserve_idler_gvd: bool = False
    registration: str = "full"
    mux_taps: int = 0
    persistent_refill: bool = False
    return_filter_halfwidth_teeth: float | None = None
    word_echo_sign: int = 0
    word_echo_transmission: float = 1.
    word_copies: int = 1
    word_phase_turns: float = 0.


def copy_factors(f):
    if f.word_copies not in (1,3):raise ValueError("Use one, a signed pair, or a three-port DFT pulse source.")
    if f.word_copies==3:
        if f.word_echo_sign:raise ValueError("Three-port DFT and two-port source cannot both be selected.")
        return np.exp(2j*np.pi*np.arange(3)*f.word_phase_turns)
    return (1.,f.word_echo_sign) if f.word_echo_sign else (1.,)


def register_guide(op, layout, periods, mode):
    """Coupon can physically trim the reference phase and group delay at one
    frequency per polarization. Material group-delay dispersion then survives."""
    if mode == "full":
        return
    if mode != "linear":
        raise ValueError("Guide registration must be full or linear.")
    indices=np.fft.fftfreq(op.c.samples)*op.c.samples/periods
    cw=2*np.pi*PITCH
    signal_center=(layout['j'].mean(axis=1)-(F-1)/2)*cw
    idler_center=(layout.get('fixed_output_center',layout['k'].mean(axis=1))-(F-1)/2)*cw
    centers=(signal_center,idler_center,idler_center+signal_center)
    for a,(offset,kind) in enumerate(((.5,"signal"),(.5,"idler"),(1.,"high"))):
        residual=.5e-6*op.material["beta2_"+kind+"_ps2_km"]*op.c.length_mm*(
            (indices+offset)[None,:]*cw-centers[a][:,None])**2
        op.phase_out[a]=op.phase_out[a][None,:]*np.exp(1j*residual)


def simulate_finite(c:Config, f:Window, raw=False, *, native_input_waves=None,
                    weights=None, output_preemphasis=None, group_ids=None, return_record=False,
                    encoded_weights=None, qpm_group=1, record_offsets=None, record_words=3):
    tic=time.monotonic()
    if c.noise:raise ValueError("Use noise ledger separately; finite function tests coherent fields.")
    if min(f.per_word, c.samples)<394 or f.periods<4 or f.pulse_train_words!=1:
        raise ValueError("Use one isolated, adequately sampled packet; periodic controls are in bus.py.")
    if f.average_words+f.release_start_words>=f.periods+.1:
        raise ValueError("Increase the padded record for this averaging interval.")
    small=replace(c,samples=f.per_word)
    _,w,x,ideal=rng_fields(small)
    selection=select(c) if group_ids is None else np.asarray(group_ids,dtype=int)
    if weights is not None:
        w=np.asarray(weights,float).reshape(WIDTH,RAILS*WIDTH)
        if native_input_waves is None:
            from bus import U
            local=np.einsum('cri,ij->crj',x,U.conj()).real.reshape(c.calls,-1)
            ideal=(local@w.T)@U.T
    preliminary,layout,pumps=construction(small,selection,w,output_preemphasis,
                                          encoded_weights=encoded_weights,qpm_group=qpm_group)
    if record_offsets is not None:
        record_offsets=np.asarray(record_offsets,dtype=int)
        if not return_record or c.rows!=1 or 0 not in record_offsets or len(np.unique(record_offsets))!=len(record_offsets):
            raise ValueError("Multiple readouts require distinct integer offsets, including 0, on a single-row bus.")
    if native_input_waves is None and f.physical_input_sorter:
        native=np.zeros((c.calls,RAILS,f.per_word),complex)
        native[...,:F]=x
        native_input_waves=np.pad(to_time(native),((0,0),(0,0),(f.per_word,f.per_word)))
    if native_input_waves is not None:
        native_input_waves=np.asarray(native_input_waves,complex)
        if native_input_waves.shape!=(c.calls,RAILS,3*f.per_word):
            raise ValueError("External input must be (calls,8,3*per_word), middle word active, tooth 0 at baseband.")
        # These reconstructions only set a convenient diagnostic reference.
        # The forward guide receives the complete supplied three-word trace.
        tooth=to_spectrum(native_input_waves[...,f.per_word:2*f.per_word])[...,:F]
        from bus import U
        xlogical=(tooth@U.conj()).real.reshape(c.calls,-1)
        ideal=(xlogical@w.T)@U.T
    if encoded_weights is not None:
        input_teeth=x if native_input_waves is None else tooth
        ideal=np.einsum('crj,rkj->ck',input_teeth.conj(),encoded_weights,optimize=True)
    if output_preemphasis is not None:
        ideal=ideal*np.asarray(output_preemphasis)[None,:]
    # Prepare the same discrete native word on a padded time axis, at least one
    # blank word before the incident pulse. Fine spectral spacing is 24/B GHz.
    samples=f.periods*f.per_word
    big=replace(c,samples=samples)
    op=Propagator(big,preliminary.qpm,periods=f.periods)
    register_guide(op,layout,f.periods,f.registration)
    calibrations=[]
    if f.calibration_iterations:
        from bus import carrier_response
        from calibrate import backward_program
        h=carrier_response(c,qpm_group)
        pumps,calibrations=backward_program(op,layout,pumps,h,f.calibration_iterations,f,
                                            relaxation=f.calibration_relaxation)
    # Independent drift/lack of full output dispersion trimming is applied
    # after programming. Static known variation can instead be recompiled.
    if f.residual_qpm_rad_per_mm:
        op.qpm=op.qpm+f.residual_qpm_rad_per_mm
    if f.preserve_idler_gvd and f.registration=="full":
        omega=(np.fft.fftfreq(samples)*samples/f.periods+.5)*2*np.pi*PITCH
        center_omega=(layout['k'].mean(axis=1)-(F-1)/2)*2*np.pi*PITCH
        residual_phase=.5e-6*CARDS[c.material]["beta2_idler_ps2_km"]*c.length_mm*(omega[None,:]-center_omega[:,None])**2
        op.phase_out[1]=op.phase_out[1][None,:]*np.exp(1j*residual_phase)
    jitter_rng=np.random.default_rng(np.random.SeedSequence([c.seed,c.output_rail,5821]))
    step=np.arange(samples)
    start=f.per_word
    u=(step-start)/f.per_word
    local_window=((u>=0)&(u<1)).astype(float)
    if f.data_edge_samples>0:
        edge=f.data_edge_samples/f.per_word
        z=np.clip(np.minimum(u,1-u)/edge,0,1)
        local_window*=np.sin(np.pi*z/2)**2
    pwin=((u>=-f.pump_extension_words/2)&(u<1+f.pump_extension_words/2+f.pump_tail_words)).astype(float)
    if f.word_echo_sign not in (-1,0,1):raise ValueError("Reduced temporal butterfly emits a signed second word.")
    signal_window=local_window
    copies=copy_factors(f)
    if len(copies)>1:
        if f.pump_extension_words or f.pump_tail_words:raise ValueError("Repeated pump words require zero independent extension.")
        pwin=sum(a*np.roll(pwin,j*f.per_word) for j,a in enumerate(copies))
        signal_window=sum(a*f.word_echo_transmission**j*np.roll(local_window,j*f.per_word) for j,a in enumerate(copies))
    external=None
    if native_input_waves is not None:
        # Work in the historical tooth-zero carrier until after applying the
        # passive R-way temporal interleaver. Its output is the selected residue
        # for a steady-state comb; finite words retain the physical delayed tails.
        ext=np.zeros((c.calls,RAILS,samples),complex)
        ext[...,:3*f.per_word]=native_input_waves
        for j,a in enumerate(copies[1:],1):
            ext[...,j*f.per_word:(j+3)*f.per_word]+=a*f.word_echo_transmission**j*native_input_waves
        if c.rows>1:
            bins=np.fft.fftfreq(samples)*samples/f.periods
            ef=to_spectrum(ext)
            external=[]
            for r in range(c.rows):
                comb=sum(np.exp(-2j*np.pi*(bins-r)*d/c.rows) for d in range(c.rows))/c.rows
                external.append(to_time(ef*comb)*np.exp(-2j*np.pi*(F//2)*u))
        else:
            external=[ext*np.exp(-2j*np.pi*(F//2)*u)]
    iv=layout['native_j']
    pi=layout['pi']
    k=layout['k']
    j=layout['j']
    phase_idx=(np.fft.fftfreq(f.per_word)*f.per_word)
    # Time per native word and field units are inherited from bus.py.
    selected=(selection[:,None]*c.rows+np.arange(c.rows)[None,:]).ravel()
    frac=len(selection)/(F/c.rows)
    stop=start+int(round(f.release_start_words*f.per_word))
    read=np.arange(stop,stop+f.per_word)
    if read[-1]>=samples:
        raise ValueError("Output plateau wraps around simulation record.")
    shutter=local_window[start:start+f.per_word]
    packet_energy=lambda v:powers(v)*f.periods
    amplitude=np.sqrt(E_PH*c.brightness)/np.sqrt(layout['fanout'])*10**(-c.input_excess_db/20)
    empty=np.zeros((c.calls,len(pi),samples),complex)
    actual=empty.copy()
    cold=0.; hot=np.zeros(c.calls); total_p=0.; peak=0.; depleted=0.; free_energy=0.
    reservoir_drift=np.zeros(c.calls)
    return_field=10**(-c.return_db/20)
    if f.return_filter_halfwidth_teeth:
        pump_offsets=np.fft.fftfreq(samples)*samples/f.periods+1
        return_field=return_field / np.sqrt(1+(np.abs(pump_offsets)/f.return_filter_halfwidth_teeth)**16)
    compensation=f.average_words if f.pump_compensation is None else f.pump_compensation
    card=CARDS[c.material]
    cthrough=10**(-c.mid_loss_db/20)
    # Data and pump words share the physical optical carrier reference.
    # Construction has already included any given input/output port insertions.
    for s in range(c.depth):
        native=np.zeros((c.calls,len(pi),f.per_word),complex)
        part=layout['subbus']*c.depth+s
        native[:,pi[:,None],iv]=x[:,part[:,None],j]*amplitude
        if f.input_delay_ps:
            native*=np.exp(-2j*np.pi*phase_idx*PITCH*f.input_delay_ps)
        if external is None:
            signal=to_spectrum(np.tile(to_time(native),(1,1,f.periods))*signal_window)
        else:
            signal_time=np.stack([external[res][:,rail] for (_,res,_),rail in zip(layout['paths'],part)],axis=1)
            signal=to_spectrum(signal_time*amplitude)
            if f.input_delay_ps:
                spectral_indices=np.fft.fftfreq(samples)*samples/f.periods
                signal*=np.exp(-2j*np.pi*spectral_indices*PITCH*f.input_delay_ps)
        pump0=to_spectrum(np.tile(to_time(pumps[s]*compensation),(1,f.periods))*pwin)
        pump=np.broadcast_to(pump0,actual.shape)
        if c.jitter_rad:
            pump=pump*np.exp(1j*jitter_rng.normal(size=(c.calls,len(pi),1),scale=c.jitter_rad))
        if s:
            actual*=cthrough
            if f.middle_band_ghz is not None:
                # Broad fourth-order super-Gaussian power BW, rather than
                # an unpriced lossless extraction of a single temporal mode.
                ff=np.fft.fftfreq(samples)*samples/f.periods+F//2
                offset=np.abs(ff[None,:]-(k.mean(axis=1))[:,None])*PITCH*1000
                actual*=np.exp(-.5*np.log(2)*(2*offset/f.middle_band_ghz)**4)[None,:,:]
        if f.persistent_refill:
            # The coupler repeatedly injects one fixed high-band waveform per
            # row and section. Its phase and energy are set from an *empty*
            # DFG section; the controller has no access to future data.
            free0=pump0*np.exp((1j*op.kprime[2]-op.loss[2])*c.length_mm)*op.phase_out[2]
            fixed=pump0-c.return_field*return_field*free0
            current=pump0.copy()
            all_incident=np.empty_like(actual)
            all_out=np.empty_like(actual)
            for t in range(c.calls):
                all_incident[t]=current
                delta=packet_energy(current-pump0).sum()/max(packet_energy(pump0).sum(),1e-30)
                reservoir_drift[t]=max(reservoir_drift[t],np.sqrt(delta))
                _,ivalue,pvalue=op.run(signal[t:t+1],actual[t:t+1],current[None,:,:])
                actual[t]=ivalue[0]
                all_out[t]=pvalue[0]
                current=fixed+c.return_field*return_field*pvalue[0]
            pump=all_incident;pout=all_out
            hot+=packet_energy(fixed).sum()/(1-c.return_field**2)
        else:
            _,actual,pout=op.run(signal,actual,pump)
            hot+=packet_energy(pump-c.return_field*pout*return_field).sum(axis=1)/(1-c.return_field**2)
        total_p+=packet_energy(pump).sum()/c.calls
        peak=max(peak,float(np.max(abs(to_time(pump if f.persistent_refill else pump0))**2)*PITCH))
        cold+=packet_energy(pump0).sum()/(1-c.return_field**2)
        free=packet_energy(pump)*10**(-card['high_db_cm']*c.length_mm/10/10)
        free_energy+=free.sum()
        depleted+=(free-packet_energy(pout)).sum()
    # FIR implementations differ in coupling and guard components. This
    # positive rectangular average has unit peak transfer over any frequency.
    amp=to_time(actual)
    width=int(round(f.average_words*f.per_word))
    t=np.arange(f.per_word)/f.per_word
    gain_factor=np.sqrt(E_PH*c.brightness)*10**(-c.gain_db/20)
    fanin=np.sqrt(layout['fanin'])
    # Each selected WDM tooth has an averaging filter. The same native mux
    # attenuates by whatever pass/final excess was specified. The analytic
    # spectrum accumulation below is a favorable ideal addition on distinct
    # orthogonal output modes; a physical final spatial WDM may introduce loss.
    by_tooth=np.zeros((c.calls,len(selected),f.per_word),complex)
    proj_integrals=np.zeros((c.calls,len(selected)),complex)
    delay_response=None
    if f.mux_taps:
        from readout import normalized_delay_response
        delay_response=normalized_delay_response(f.average_words,f.periods,f.per_word,f.mux_taps)
    if record_words not in (3,5,7):raise ValueError("Use a centered odd-sized physical readout of 3, 5 or 7 words.")
    exit_record=np.zeros((c.calls,record_words*f.per_word),complex) if return_record else None
    if record_offsets is not None:
        adjacent_record=np.zeros((len(record_offsets),c.calls,record_words*f.per_word),complex)
    half=record_words//2
    longread=np.arange(stop-half*f.per_word,stop+(half+1)*f.per_word)
    valid=(longread>=0)&(longread<samples)
    if return_record and record_words==3 and not np.all(valid):
        raise ValueError("Increase periods to cover three output words including both guard bands.")
    longt=(longread-stop)/f.per_word
    longread=np.clip(longread,0,samples-1)
    for ci,nk in enumerate(selected):
        path_ix=np.flatnonzero(np.any(k==nk,axis=1))
        freq=nk-F//2
        dc=amp[:,path_ix,:]*np.exp(-2j*np.pi*freq*(u+f.registration_words))
        # per-path sum commutes with fixed linear filter
        dc=dc.sum(axis=1)
        cum=np.cumsum(np.concatenate([np.zeros((c.calls,1)),dc],axis=1),axis=1)
        delay=read-width+1
        # Samples before index 0 are blank apart from dispersive tails. Full
        # native packet precedes read; larger pads check periodic leakage.
        if delay_response is None:
            fir=(cum[:,read+1]-cum[:,np.maximum(delay,0)])/width
        else:
            filtered=to_time(to_spectrum(dc)*delay_response)
            fir=filtered[:,read]
        integrals=dc.sum(axis=1)/f.per_word
        common=10**(-c.output_excess_db/20)/(gain_factor*fanin)
        if return_record:
            lc=(cum[:,longread+1]-cum[:,np.maximum(longread-width+1,0)])/width if delay_response is None else filtered[:,longread]
            if not np.all(valid):lc=lc*valid
            # Native input/output waveforms use the lowest tooth as electrical
            # baseband. Keep the true optical attenuation before output gain.
            exit_record+=lc * np.exp(2j*np.pi*nk*longt)[None,:] * common*10**(-c.gain_db/20)
            if record_offsets is not None:
                for channel,offset in enumerate(record_offsets):
                    if offset==0:continue
                    other=nk+offset
                    if not 0<=other<F:
                        raise ValueError("Selected adjacent readout outside the native grid.")
                    dc_other=amp[:,path_ix,:].sum(axis=1)*np.exp(-2j*np.pi*(other-F//2)*(u+f.registration_words))
                    if delay_response is None:
                        cumulative=np.cumsum(np.pad(dc_other,((0,0),(1,0))),axis=1)
                        lc_other=(cumulative[:,longread+1]-cumulative[:,np.maximum(longread-width+1,0)])/width
                    else:
                        lc_other=to_time(to_spectrum(dc_other)*delay_response)[:,longread]
                    if not np.all(valid):lc_other=lc_other*valid
                    adjacent_record[channel]+=lc_other*np.exp(2j*np.pi*other*longt)[None,:]*common*10**(-c.gain_db/20)
        proj_integrals[:,ci]=integrals*common/compensation
        by_tooth[:,ci,:]=common*fir*np.exp(2j*np.pi*freq*t)*shutter
    ref=ideal[:,selected,None]*np.exp(2j*np.pi*(selected-F//2)[None,:,None]*t)*shutter
    target=ref.sum(axis=1)
    measured=by_tooth.sum(axis=1)
    diff=measured-target
    energy=np.vdot(target,target).real
    fit=np.vdot(target,measured)/max(energy,1e-25)
    def relative(a,b):
        return float(np.linalg.norm(a-b)/max(np.linalg.norm(b),1e-25))
    read_ratio=powers(measured)/np.maximum(powers(target),1e-22)
    supplied=1000*RAILS/frac/(RAILS*WIDTH)**2*(cold/c.reads + hot.mean()*(1-1/c.reads))
    out=dict(config=asdict(c),window=asdict(f),selected=selected.tolist(), observed_sections=c.depth*len(pi)*c.calls,
        cold_weight_fj_mac=float(cold*1000*RAILS/frac/(RAILS*WIDTH)**2),
        hot_weight_fj_mac=float(hot.mean()*1000*RAILS/frac/(RAILS*WIDTH)**2),
        calibration_relative_errors_by_reverse_section=calibrations,
        relative_finite_word_field_rms=relative(measured,target), mean_fitted_field_gain_db=float(20*np.log10(abs(fit))),
        residual_after_scalar_fit=float(np.linalg.norm(measured-fit*target)/np.sqrt(max(energy,1e-25))),
        duration_normalized_projection_rms=relative(proj_integrals,ideal[:,selected]),
        mean_vector_local_gain_db=float(10*np.log10(read_ratio).mean()), min_vector_local_gain_db=float(10*np.log10(read_ratio).min()),
        supplied_weight_fj_mac=float(supplied), guided_weight_fj_mac=float(total_p*1000*RAILS/frac/(RAILS*WIDTH)**2),
        pump_peak_W=peak, fractional_loaded_pump_loss_vs_free=float(depleted/max(free_energy,1e-22)),
        elapsed_seconds=time.monotonic()-tic)
    if f.persistent_refill:
        out['max_relative_circulating_weight_drift_by_read']=reservoir_drift.tolist()
        out['coherent_field_relative_rms_by_read']=(np.sqrt(powers(diff)/np.maximum(powers(target),1e-22))).tolist()
    if record_offsets is not None:
        adjacent_record[np.flatnonzero(record_offsets==0)[0]]=exit_record
        return out,adjacent_record
    if return_record:return out,exit_record
    if raw:return out, measured,target,by_tooth
    return out


if __name__=="__main__":
    print(json.dumps(simulate_finite(Config(groups=3,calls=2),Window()),indent=1))
