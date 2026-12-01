"""Check two independently programmed ideal row banks feeding physical PPLN restorers.

The matrix inside this diagnostic is the phase-registered, ideal transmission
of the selected row teeth. A separate multi-idler screen is required for
matrix-port noise and practical filter/temporal assembly. The optical output
record is passed to the next stage before its mode-selective input projection.
"""
from dataclasses import asdict, dataclass, replace
import math
import numpy as np
from scipy.linalg import hadamard

MIX = hadamard(8) / np.sqrt(8.)

from amplifier import CascadedPSA, NativePSA, ParallelPSA, Pump, N, RAILS, D, F, native_spectra, logical_coordinates


@dataclass(frozen=True)
class Candidate:
    loss_db: float = 40.
    output_length_mm: float = 4.
    output_nominal_extra_db: float = 0.
    mask_boost_db: float = 0.
    output_coupler: float = .56629
    output_feed_loading: float = 1.30 * 128./132
    input_gain_db: float = 0.
    input_length_mm: float = .82
    input_extra_db: float = 0.
    input_feed_scale: float = 1.
    input_coupler: float = .56629
    guard_ps: float = 3.
    return_db: float = 1.7
    eta: float = 20.44
    brightness: float = 500000.
    terminal_pad: float = 8.
    terminal_order: int = 4
    # Equal to 1 at a vacuum-limited dot output; values >1 add noise at the
    # same reference plane to study spontaneous emission or extra spatial modes.
    matrix_noise_factor: float = 1.
    # One fixed, noise-free pre-emphasis per *output carrier* compensates the
    # measured nominal terminal transfer, preserving Hermitian symmetry.
    preemphasis: bool = False
    effective_stage_error: float = 0.
    rail_mixers: bool = False
    mixer_insertion_db: float = .3
    output_pump_group: int = 1
    input_pump_group: int = 1
    output_length_ratio: float = 1.1
    input_length_ratio: float = 1.1
    handoff_db: float = .35
    # Odd spectral phase preserves the real envelope addressed by the PSA.
    # The coefficient is specified by physical group delay at the edge tooth.
    output_dispersion_edge_ps: float = 0.
    decoder_insertion_db: float = .3
    output_copies: int = 1
    input_copies: int = 1
    copy_component_insertion_db: float = .15
    input_cold_scale: float = 1.
    output_cold_scale: float = 1.
    front_first_fraction: float = 1.
    front_second_length_ratio: float = 1.
    front_second_feed_scale: float = 1.
    oversample: int = 4
    slices: int = 5
    steps: int = 4


def pump_settings(spec, *, input_side=False):
    p = Pump(nominal_gain_db=spec.loss_db+spec.output_nominal_extra_db,
             length_mm=spec.output_length_mm, coupling=spec.output_coupler,
             return_db=spec.return_db, feed_loading=spec.output_feed_loading,
             guard_ps=spec.guard_ps, terminal_pad=spec.terminal_pad,
             terminal_order=spec.terminal_order, brightness=spec.brightness,
             oversample=spec.oversample, slices=spec.slices, steps=spec.steps,
             eta_shg_Wcm2=spec.eta,group=spec.output_pump_group,
             length_ratio=spec.output_length_ratio,handoff_db=spec.handoff_db,
             cold_amplitude_scale=spec.output_cold_scale)
    if input_side:
        return replace(p, nominal_gain_db=spec.input_gain_db + spec.input_extra_db,
                       length_mm=spec.input_length_mm, coupling=spec.input_coupler,
                       group=spec.input_pump_group,length_ratio=spec.input_length_ratio,
                       cold_amplitude_scale=spec.input_cold_scale,
                       terminal_order=0, feed_loading=spec.input_feed_scale *
                       (10**(spec.input_gain_db/10)-1)*D/132)
    return p


def draw_inputs(seed, calls, challenge):
    rng = np.random.default_rng(seed+721)
    xs = rng.uniform(-np.sqrt(3.), np.sqrt(3.), (calls, N))
    if challenge in ('focus', 'hidden_focus', 'single_coordinate') or challenge.startswith('coordinate-'):
        src = np.sign(xs[0])*np.sqrt(np.mean(xs[0]**2))
        if challenge in ('focus','hidden_focus'):
            hard = np.zeros(N)
            hard[:D] = np.sign(rng.normal(size=D))
        else:
            ii=int(challenge.split('-')[1]) if challenge.startswith('coordinate-') else 0
            hard = np.zeros(N); hard[ii] = 1.
        if challenge=='hidden_focus':
            hard=(MIX @ hard.reshape(RAILS,D)).ravel()
        hard *= np.linalg.norm(src)/np.linalg.norm(hard)
        xs[:] = src
        stress=(src,hard,src)
    elif challenge=='dense':
        stress=None
    else:
        raise ValueError(f"Unknown matrix challenge {challenge}")
    return xs,stress


def weight(seed, stage, stress):
    if stress is not None:
        diff=stress[stage]-stress[stage+1]
        return np.eye(N)-2*np.outer(diff,diff)/(diff@diff)
    npr = np.random.default_rng(seed+437+stage)
    w = npr.normal(size=(N,N))
    return w/np.linalg.norm(w,axis=1,keepdims=True)


def evaluate(spec, seed=1002881, calls=8, challenge='dense', *, records=False, progress=None):
    ref = float(spec.loss_db)
    matrix_amp = 10**(-(spec.loss_db+spec.input_gain_db-spec.mask_boost_db)/20)
    mixer_t = 10**(-spec.mixer_insertion_db/20) if spec.rail_mixers else 1.
    decoder_t=10**(-spec.decoder_insertion_db/20) if spec.output_dispersion_edge_ps else 1.
    banks_with_copies=int(spec.output_copies>1)+int(spec.input_gain_db>0 and spec.input_copies>1)
    copy_t=10**(-2*spec.copy_component_insertion_db*banks_with_copies/20)
    # With one populated spatial supermode an ideal 1:K split then coherent
    # K:1 recombiner has unity power transfer. Only actual excess is paid.
    matrix_amp /= mixer_t**2 * decoder_t * copy_t
    if not (calls>1 and spec.matrix_noise_factor>=1):
        raise ValueError("Use at least two reads, and at least vacuum on the conjugator output.")
    x, stress = draw_inputs(seed, calls, challenge)
    out, incoming, clean_target = [], None, x
    for stage in range(2):
        psa_seed = seed+91201*stage
        def amplifier(p,side_seed,k):
            return (NativePSA(p,side_seed) if k==1 else
                    ParallelPSA(p,side_seed,k,spec.copy_component_insertion_db))
        output = amplifier(pump_settings(spec),psa_seed,spec.output_copies)
        front = amplifier(pump_settings(spec,input_side=True),psa_seed+10119,spec.input_copies) if spec.input_gain_db else None
        if spec.front_first_fraction<1 and spec.input_gain_db:
            if spec.input_copies!=1:
                raise ValueError("Select split copies or two distinct low-gain front stages.")
            ratio=spec.front_first_fraction
            first=replace(spec,input_gain_db=spec.input_gain_db*ratio,input_extra_db=spec.input_extra_db*ratio)
            second=replace(spec,input_gain_db=spec.input_gain_db*(1-ratio),input_extra_db=spec.input_extra_db*(1-ratio),
                           input_length_mm=spec.input_length_mm*spec.front_second_length_ratio,
                           input_feed_scale=spec.front_second_feed_scale*10**(first.input_gain_db/10)*spec.input_feed_scale)
            front=CascadedPSA(pump_settings(first,input_side=True),pump_settings(second,input_side=True),psa_seed+10119)
        # A nonuniform residual gain calibrated to one measured per-carrier
        # terminal spectral response can be absorbed into the optical weights.
        carrier_h = output.cell.out_filter[(np.arange(132)*3)]
        trim = (1/carrier_h if spec.preemphasis else np.ones_like(carrier_h))
        if spec.output_dispersion_edge_ps:
            edge=65.5; omega=2*np.pi*edge/ output.cell.T
            # d/d(angular frequency) [phase] at comb edge = named group delay.
            def phi(bins):
                # Extend with constant group delay outside the used band to keep
                # the numerical period and causal alignment well resolved.
                q=(bins-edge)/edge
                return (spec.output_dispersion_edge_ps*omega/3 *
                        np.where(abs(q)<=1,q**3, np.sign(q)*(1+3*(abs(q)-1))))
            trim = trim * np.exp(1j*phi(np.arange(F)))
            decoder=decoder_t*np.exp(-1j*phi(output.cell.f))
        w = weight(seed, stage, stress)
        rng=np.random.default_rng(seed+89137+stage)
        dx=clean_target@w.T
        stage_out=[]
        gains=[]; desired=[]; squared=[]; logical_err=[]; spill=[];clean_err=[]
        for j in range(calls):
            truthwave=output.spectrum_to_wave(native_spectra(dx[j]))
            energy_target=np.vdot(truthwave,truthwave).real
            if incoming is None:
                signal=output.spectrum_to_wave(native_spectra(x[j]))
                signal=signal+output.vacuum(signal.shape)
            else:
                signal=incoming[j]
            ideal_consumed=logical_coordinates(output.wave_to_spectrum(signal))
            if spec.rail_mixers:
                signal=mixer_t*(MIX @ signal)+output.vacuum(signal.shape,1-mixer_t**2)
            if front:
                signal,_=front.apply(signal)
            z=logical_coordinates(output.wave_to_spectrum(signal))
            if front:
                z=(front.rail_trim[:,None]*z.reshape(-1,RAILS,D)).reshape(-1,N)
            if spec.rail_mixers:
                z=(MIX.T @ z.reshape(-1,RAILS,D)).reshape(-1,N)
            value=z.conj()@w.T
            if spec.rail_mixers:
                value=(MIX @ value.reshape(-1,RAILS,D)).reshape(-1,N)
            physical=native_spectra(value)*trim*output.rail_trim[:,None]
            if spec.effective_stage_error:
                # Isotropic per-output quadrature error, units of nominal
                # logical amplitude. It is an explicit sensitivity only.
                physical+=native_spectra(rng.normal(size=N)*spec.effective_stage_error *
                                                      np.linalg.norm(value)/np.sqrt(N))*trim
            raw=output.spectrum_to_wave(matrix_amp*physical)
            # A phase-conjugating map y=C x* requires a spontaneous idler term
            # with commutator I+C C†. The second independent mode below gives
            # C C† directly in the finite-word accepted subspace; the matrix
            # solver may specify excess beyond this minimum spectral model.
            raw+=output.vacuum(raw.shape,spec.matrix_noise_factor)
            image=output.vacuum(raw.shape)
            image_coordinates=logical_coordinates(output.wave_to_spectrum(image))
            raw+=output.spectrum_to_wave(native_spectra((matrix_amp*image_coordinates.conj())@w.T)*trim)
            field,pre_noise=output.apply(raw)
            if spec.output_dispersion_edge_ps:
                field=output.cell.advance(field,decoder)+output.vacuum(field.shape,1-decoder_t**2)
                pre_noise=output.cell.advance(pre_noise,decoder)
            if spec.rail_mixers:
                field=mixer_t*(MIX.T @ field)+output.vacuum(field.shape,1-mixer_t**2)
                pre_noise=mixer_t*(MIX.T @ pre_noise)
            matched=ideal_consumed.conj()@w.T
            matched_reference=output.spectrum_to_wave(native_spectra(matched))
            norm_here=np.vdot(matched_reference,matched_reference).real
            gain=20*np.log10(max(1e-12,abs(np.vdot(matched_reference,pre_noise))/norm_here))
            gains.append(float(gain))
            desired.append(float(energy_target))
            squared.append(float(np.vdot(field-truthwave,field-truthwave).real))
            clean_err.append(float(np.linalg.norm(pre_noise-truthwave)**2))
            normdx=float(np.dot(dx[j],dx[j]))
            logical_est=logical_coordinates(output.wave_to_spectrum(field)).real
            logical_err.append(float(np.sum((logical_est-dx[j])**2)/normdx))
            spill.append(float((np.sum(abs(field[...,:output.fs])**2)+np.sum(abs(field[...,2*output.fs:])**2))/energy_target))
            stage_out.append(field)
            if progress is not None and ((j+1)%64==0 or j+1==calls):
                progress(stage+1,j+1,math.sqrt(sum(squared)/sum(desired)),float(min(gains)),output.meter(),front.meter() if front else None)
        downstream=output.meter(); upstream=front.meter() if front else None
        totals=downstream['supplied_fj_mac']+(upstream['supplied_fj_mac'] if front else 0)
        out.append(dict(stage=stage+1, output_restorer=downstream, input_amplifier=upstream,
                        total_amplifier_fj_mac=totals,
                        min_local_gain_db=min(gains), median_local_gain_db=float(np.median(gains)),
                        whole_record_field_rms=math.sqrt(sum(squared)/sum(desired)),
                        logical_real_coordinate_rms=math.sqrt(float(np.mean(logical_err))),
                        coherent_and_upstream_rms=math.sqrt(sum(clean_err)/sum(desired)),
                        mean_outside_word_fraction=float(np.mean(spill)),
                        last_local_gain_db=gains[-1],
                        per_vector_local_gain_db=(gains if records else None),
                        per_vector_rms=([math.sqrt(e/t) for e,t in zip(squared,desired)] if records else None)))
        incoming=stage_out
        clean_target=dx
    return dict(settings=asdict(spec),seed=seed, calls=calls, challenge=challenge,
                stages=out, mean_amplifier_fj_mac=float(np.mean([s['total_amplifier_fj_mac'] for s in out])),
                rms_1=out[0]['whole_record_field_rms'],rms_2=out[1]['whole_record_field_rms'],
                min_local_gain_db=min(s['min_local_gain_db'] for s in out),
                amplifier_peak_w=max(m['actual_peak_w_per_guide'] for s in out
                           for m in (s['output_restorer'],s['input_amplifier']) if m),
                # Optical weight cost scales with matrix field amplitude squared.
                # Supply the exact frequency-specific correction to the compiler
                # for reproducible end-to-end prices when pre-emphasis is enabled.
                matrix_field_scale_vs_40db=10**((40-ref-spec.input_gain_db+spec.mask_boost_db)/20)/mixer_t**2/decoder_t/copy_t,
                mean_preemphasis_power=float(np.mean(abs(trim)**2)*np.mean(output.rail_trim**2)*
                                              (np.mean(front.rail_trim**2) if front else 1.)))
