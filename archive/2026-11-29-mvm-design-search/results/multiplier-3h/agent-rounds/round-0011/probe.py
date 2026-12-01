"""Finite-packet hybrid of the round-8 spatial mesh and round-7 inverse-RC EO drive.
Run: OPENBLAS_NUM_THREADS=1 /home/cadmium/miniconda3/envs/decoherence/bin/python -B probe.py
"""
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

HERE = Path(__file__).resolve().parent
SEED = 631936  # common historical paired control seed; separate holdout seeds below
N = 16
PITCH = 25.
T = 40.
BRIGHT = 60000
EU = BRIGHT * 6.62607015e-34 * 299792458 / 1540e-9 * 1e12  # pJ
VP = 2.
LIMIT = 2.5
GUARD = 12.
UPDATE = .5
CAP = 100.
MODES = np.arange(N)
SHIFT = N//2 - MODES


def archived(round_number):
    path = HERE.parent / f'round-{round_number:04d}' / 'probe.py'
    spec = importlib.util.spec_from_file_location(f'optical_round_{round_number}', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

mesh_model = archived(8)
input_model = archived(7)


@lru_cache(None)
def drives(kind, m, pole, actual_pole, skew, insertion, bits, equalize=True, trim=()):
    """Open-loop electrical program and analytically integrated one-pole response.
    command is the matched load voltage before its EO bandwidth limitation.
    First and last 12 ps are dark; all commanded samples including these are charged.
    """
    sections = np.abs(SHIFT) if kind == 'segmented' else (SHIFT != 0).astype(int)
    count = np.maximum(sections, 1)
    samples = int(round((T+2*GUARD)/UPDATE))
    edges = np.linspace(-GUARD, T+GUARD, samples+1)
    def voltage(t):
        # Centered saw has a known pi*k static port sign, absorbed in W.
        ramp = 2*VP*(np.clip(t, 0, T)/T-.5)*SHIFT[:, None]/count[:, None]
        if kind == 'wrapped':
            ramp = (ramp + VP) % (2*VP) - VP
        return ramp
    v = voltage(edges)
    if kind == 'wrapped':
        # At exact endpoint discontinuities use the one-sided in-window values.
        v[:,edges<=0] = voltage(np.array([1e-9]))
        v[:,edges>=T] = voltage(np.array([T-1e-9]))
    if trim:
        v += np.asarray(trim)[:,None] * VP / (np.pi*count[:,None])
    v *= np.minimum(1., np.minimum((edges+GUARD)/GUARD,(T+GUARD-edges)/GUARD))[None,:]
    rc = 1000/(2*np.pi*pole)
    decay = np.exp(-UPDATE/rc)
    raw = (v[:,1:] - decay*v[:,:-1])/(1-decay) if equalize else (v[:,1:]+v[:,:-1])/2
    command = np.clip(raw, -LIMIT, LIMIT)
    quantum = LIMIT/(2**(bits-1)-1)
    command = np.round(command/quantum)*quantum
    actual_rc = 1000/(2*np.pi*actual_pole)
    a = np.exp(-UPDATE/actual_rc)
    end = lfilter([1-a],[1,-a],command,axis=-1)
    start = np.column_stack([np.zeros(N),end[:,:-1]])
    t = (np.arange(m)+.5)*T/m-skew
    j = np.floor((t+GUARD)/UPDATE).astype(int)
    within = (t+GUARD) - j*UPDATE
    analog = command[:,j]+(start[:,j]-command[:,j])*np.exp(-within/actual_rc)
    phase = np.pi/VP*sections[:,None]*analog
    bank = np.exp(1j*phase)
    loss = 10**(-insertion*sections/20)
    # V^2/R times ps gives pJ. Matched source dissipates as much as load.
    load_pj = float(np.sum(sections[:,None]*command**2)*UPDATE/50.)
    return bank, loss, dict(sections=int(sections.sum()), max_sections_in_series=int(max(sections)),
        max_requested_voltage=float(abs(raw).max()),max_command_voltage=float(abs(command).max()),
        clipped_command_section_samples=int(np.sum(sections[:,None]*(abs(raw)>LIMIT))),
        electrode_load_pj=load_pj, source_termination_pj=load_pj,
        rf_wall_pj=2*load_pj/.4, fixed_waveform_sample_updates=int(sections.sum()*samples))


def metrics(full, ref, waves):
    ideal = ref@waves
    e = full-ideal
    projected = full@waves.conj().T/full.shape[-1]
    gains = np.sum(ideal.conj()*full,axis=1)/np.sum(abs(ideal)**2,axis=1)
    amp_db = 20*np.log10(np.maximum(abs(gains),1e-20))
    err = np.linalg.norm(e,axis=1)/np.linalg.norm(ideal,axis=1)
    return dict(full_field_rms=float(np.linalg.norm(e)/np.linalg.norm(ideal)), per_column_rms=err.tolist(),
        per_column_projected_gain_db=amp_db.tolist(),per_column_projected_phase_rad=np.angle(gains).tolist(),
        total_power_gain_db=(10*np.log10(np.sum(abs(full)**2,axis=1)/np.sum(abs(ideal)**2,axis=1))).tolist(),
        I_absolute_rms=float(np.mean((projected-ref).real**2)**.5),Q_absolute_rms=float(np.mean((projected-ref).imag**2)**.5),
        native_relative_rms=float(np.linalg.norm(projected-ref)/np.linalg.norm(ref)),
        outside_native_over_target_power=float((np.linalg.norm(full-projected@waves)/np.linalg.norm(ideal))**2),
        first_row_absolute_error=abs(projected[:,0]-ref[:,0]).tolist())


DEFAULT = dict(kind='segmented',pole=80.,actual_pole=80.,skew=0.,insertion=.12,bits=10,
        equalize=True, edge=.3, noise=True, m=512, cap_pj=4., mesh_bits=10,
        calibrate=False, calibration_skew=None, calibration_pole=None)


def trial(seed,b,case,role,**change):
    cfg=DEFAULT|change
    w,v,x = input_model.operands(seed,N,b,case)
    t=(np.arange(cfg['m'])+.5)*T/cfg['m']
    waves=np.exp(2j*np.pi*MODES[:,None]*t/T)
    field=x@waves
    ref=x.copy()
    stages=[]
    for depth,weight in enumerate((w,v)):
        def bank(direction):
            skew=cfg['skew']*direction
            trim=()
            if cfg['calibrate']:
                pole=cfg['calibration_pole'] or cfg['actual_pole']
                dt=cfg['calibration_skew']
                calibration=drives(cfg['kind'],cfg['m'],cfg['pole'],pole,
                    skew if dt is None else direction*dt,cfg['insertion'],cfg['bits'],cfg['equalize'])[0]
                ideal=np.exp(2j*np.pi*SHIFT[:,None]*(t/T-.5))
                # A phase-referenced pilot measures one complex overlap per lane.
                # One static phase pedestal per ramp; no fit to W, V or X.
                trim=tuple(-np.angle(np.mean(calibration*ideal.conj(),axis=-1)))
            return drives(cfg['kind'],cfg['m'],cfg['pole'],cfg['actual_pole'],skew,
                    cfg['insertion'],cfg['bits'],cfg['equalize'],trim)
        up,loss,elec=bank(1)
        down,_,elec_down=bank(-1)
        # Route signs arise because the ramp crosses zero at the packet center.
        signed_inverse = (-1.)**SHIFT / loss
        design = signed_inverse[:,None]*weight*signed_inverse[None,:]
        mat,alpha,mesh_drive = mesh_model.mesh(design,cfg['mesh_bits'])
        mesh_loss_db=.04*(4*N-5)+.20
        loss_net=10**(-(2*.65+mesh_loss_db)/10)
        common = mesh_model.sort_port(field,N,cfg['edge'])*loss[None,:,None]*up
        spec=np.fft.fft(common,axis=-1,norm='forward')
        pow_bins = np.sum(abs(spec)**2,axis=(0,1))
        common_outside = 1-pow_bins[N//2]/sum(pow_bins)
        low = (mat@common)*down.conj()*loss[None,:,None]
        pre = mesh_model.combine(low,cfg['edge'])*np.sqrt(loss_net)
        # Band-defined phase-insensitive amplifier: flat gain in 4N modes,
        # out-of-band samples bypass at unity and enter the next optical layer.
        spectrum = np.fft.fft(pre,axis=-1,norm='forward')
        band = (np.arange(4*N)-2*N+N//2)%cfg['m']
        incident = np.sum(abs(spectrum[:,band])**2,axis=-1)*EU
        req=alpha**2/loss_net
        g0=min(req,CAP)
        nf=1.58
        noise_unit=len(band)*EU*nf/BRIGHT
        g=np.minimum(g0,np.maximum(1.,(cfg['cap_pj']+noise_unit)/(incident+noise_unit)))
        variance=nf*(g-1)/BRIGHT
        spectrum[:,band] *= np.sqrt(g[:,None])
        if cfg['noise']:
            rng=np.random.default_rng([seed+900,depth,91])
            z=(rng.normal(size=(b,len(band),2))@np.array([1,1j]))*np.sqrt(variance[:,None]/2)
            # FFT coefficients refer to t=0.5 sample. Noise phases are circular.
            spectrum[:,band]+=z
        field=np.fft.ifft(spectrum,axis=-1,norm='forward')
        ref=ref@weight.T
        ft=np.fft.fft(field,n=4*cfg['m'],axis=-1)
        out_power=np.sum(abs(ft)**2,axis=0)
        outside=abs(np.fft.fftfreq(4*cfg['m'],T/cfg['m'])-(N-1)/(2*T))>3.25
        rails=dict(rf_waveforms_amps_and_terminations=(elec['rf_wall_pj']+elec_down['rf_wall_pj'])*b,
            fixed_RF_waveform_DAC=2*elec['fixed_waveform_sample_updates']*.001*b,
            incoming_W=N**2*.001*b,mesh_DAC=(N*N+2*N)*.001*b,mesh_capacitors=mesh_drive*b,
            sorter_gates=2*4*(N-1)*.005*b,coherent_recovery=float(np.sum((g-1)*incident+len(band)*EU*variance)/.121))
        stats=metrics(field,ref,waves)
        stages.append(dict(**stats,nominal_raw_gain_db=-10*np.log10(req),requested_gain_db=10*np.log10(req),
                applied_gain_db=(10*np.log10(g)).tolist(),saturated_columns=int(sum(g<g0-1e-9)),
                common_skirt_power_fraction=float(common_outside),common_emitted_grid_bins_above_1ppm=int(sum(pow_bins>pow_bins.sum()*1e-6)),
                output_finite_packet_energy_outside_6p5_THz=float(out_power[outside].sum()/out_power.sum()),
                peak_common_spectrum_edge_power_fraction=float(pow_bins[cfg['m']//2-2:cfg['m']//2+3].sum()/pow_bins.sum()),
                partial_wall_pJ_by_rail=rails, partial_fj_per_useful_MAC=sum(rails.values())*1000/(N**2*b)))
    return dict(role=role,family='EO translated common-carrier spatial mesh',R=N,K=N,B=b,seed=seed,case=case,
                settings=cfg, useful_real_MACs_per_layer=N*N*b,unique_weights_per_layer=N*N,
                charged_fresh_weights_per_layer=N*N*b, independent_native_outputs_per_layer=N*b,
                installed_translation_lane_guides=2*(N-1), useful_translation_lane_visits_per_layer=2*(N-1)*b,
                installed_translation_electrodes=2*elec['sections'],illuminated_electrode_visits=2*elec['sections']*b,
                useful_MACs_per_illuminated_electrode=N*N/(2*elec['sections']),GMAC_s_per_installed_translation_lane=N*N/(2*(N-1)),
                nonlinear_guide_visits=0, drive_per_bank_per_frame=elec, output_bank_drive_per_frame=elec_down,
                optional_incident_X_launch_wall_pJ=float(EU*np.sum(abs(x)**2)/.40), stages=stages,
                cascade_fresh_partial_fj_MAC=float(np.mean([s['partial_fj_per_useful_MAC'] for s in stages])),
                passing=all(max(s['per_column_rms'])<=.1 and max(abs(np.array(s['per_column_projected_gain_db'])))<=1
                            and s['requested_gain_db']<=20 for s in stages))


SETTINGS=dict(seed=SEED,evidence='conditional finite-packet field simulation, no hardware validation',
    photons_per_unit=BRIGHT,data_wavelength_nm=1540,native_teeth=N,pitch_GHz=PITCH,packet_ps=T,frame_ps=1000,
    protocol='Fresh digital real W. Each independent column uses its own 1 ns frame, all writes, optical traversals and RF pulses charged every time. Two independent layer banks, each one completed vector/ns. R*K*B per layer including complex stress, no extra MACs for IQ. No reuse credit.',
    construction='Two round-8 switched cyclic Fourier sorters, reciprocal at output. Each occupied j port moves by (8-j)*25 GHz to carrier 8 by phase modulation. Signed multi-turn ramp divided among |8-j| series electrodes on that lane, zero for j=8. Opposite ramp restores each output. No resets during data. Centering the ramps adds (-1)^(8-j), corrected at both sides in the real SVD compiler. Per-lane insertion also inverted before SVD. A single amplifier restores the spectral-norm scaling. All retained complex time samples enter V without projection or refit.',
    model='Each sorter has 0.65 dB insertion and finite .30 ps switch edge. Accepted cyclic packet operator from round 8; other ports and mis-timed light assumed dumped, guard leakage and delay dispersion unmodeled. Mesh uses 240 adjacent Givens cells, 16 attenuators, 32 signs and equal path loss .04*(4N-5)+.20 dB. IQ propagated by each real rotation. Two independent matrices W,V with entries N(0,1/N); law allows any finite dense W, recovery hardware limits its scale.',
    drivers='Signed 2 V per pi phase electrodes. Identical sections receive time-aligned replicas after optical flight compensation; per-section .12 dB insertion. True RC response with edge-targeted causal ZOH inverse for preknown 40 ps ramp; 12 ps pre/post ramps, 0.5 ps updates, 10-bit +/-2.5 V driver, 80 GHz single pole. One source and one 50 ohm load dissipate equal voltage-squared energy; .40 driver efficiency. Fixed waveform DAC 1 fJ/sample/section, full 64 ps cold program each pulse. Idle zeros uncharged. Static mesh 10 fF and 2 V/pi, 1 fJ per setting and incoming scalar, gates 5 fJ/transition.',
    amplifier='4N contiguous Fourier-slot modes centered around native band; out-of-band unity bypass. Gain set by W only, 20 dB request gate, 4 pJ in-band signal+expected ASE output cap; saturation modeled per packet. 1.58(G-1) added photons per in-band complex mode, 12.1% wall efficiency. Band-selective gain and guard extinction conditional. Report total power and per-column projected complex gain relative to unscaled ideal; RMS includes orthogonal fields.',
    components='Per layer 2 Fourier hybrids, 2 sixteen-way split/collect networks, 30 switched-delay arms with 2 switches/arm, 2N lane paths including two center bypasses, one broadband real SVD mesh and one amplifier. Segmented architecture has 30 modulated lane guides (128 electrodes total), wrapped architecture 30 guides/30 electrodes. Distinct W controls 288 including signs. One pipelined layer: 256 GMAC/s total, 8.533 GMAC/s per installed modulated guide (2 per electrode at 128 electrodes); passive mesh and sorters also required. Two-layer pipeline doubles the inventory. No optical compute pump, OEO readout, or signal writer. The input and output are the same 16-tooth signed phase-referenced comb.',
    spectral_budget=dict(weight_pump_teeth=0,source_active_native_teeth=16,native_span_THz=.375,passes_teeth_caps=[64,128,256,516],source_center_span_limit_THz=6.5,nonlinear_idler_teeth=0,ideal_translations_per_frame=30,expected_common_centers=1,expected_output_centers=16,note='Emitted EO sidebands and finite-packet skirts are not additional MACs. Untruncated Fourier series can have infinitely many sidebands. Rows report detected within-window common-rail centers above 1ppm and fraction of zero-padded output packet spectrum outside 6.5 THz (centered at the native comb midpoint, resolved only to simulation Nyquist).'),
    omissions='Pre-encoded optical X; optional data launch at 40% net efficiency scales with sum |X|^2 * 0.00774 pJ/.40. No runtime I/Q receivers/writers. Excludes SVD arithmetic, delivery beyond assumed digital W port, static bias and tuning, phase/clock locking, idle RF/DAC/amplifier power, active cooling, DAC clock distribution, wiring and dielectric loss beyond terminations. EO response, segmented synchronization, mesh loss, receiver-independent noise bandwidth and pulsed switch edges assumed, not measured.',
    parent_sources=['agent-rounds/round-0007/probe.py','agent-rounds/round-0008/probe.py','semantic/reviewed-rounds/round-0007.json','semantic/reviewed-rounds/round-0008.json','agent-rounds/round-0007/measurements.json','results/native-width-comparison/round-001/scaling.json','archive/2026-11-25-mvm/notes/scattering_multipliers.md'])


def save(rows):
    summary={}
    for key in sorted({(r['role'],r['settings']['kind'],r['B']) for r in rows if 'drive_per_bank_per_frame' in r}):
        group=[r for r in rows if r.get('role')==key[0] and r['settings']['kind']==key[1] and r['B']==key[2]]
        def span(values):return np.quantile(values,[0,.5,1]).tolist()
        summary[' '.join(map(str,key))]=dict(n=len(group),passed=sum(r['passing'] for r in group),
            cascade_rms_min_median_max=span([r['stages'][1]['full_field_rms'] for r in group]),
            fresh_fj_MAC_min_median_max=span([r['cascade_fresh_partial_fj_MAC'] for r in group]),
            worst_column_rms=max(max(r['stages'][1]['per_column_rms']) for r in group))
    finding='In the matched B=3 pilot, dividing the phase ramp among electrodes reduced two-layer RMS from {:.2%} to {:.2%}.'.format(
        summary['paired pilot wrapped 3']['cascade_rms_min_median_max'][1],
        summary['paired pilot segmented 3']['cascade_rms_min_median_max'][1])
    data=dict(seed=SEED,settings=SETTINGS,summary=summary,rows=rows,finding=finding)
    (HERE/'measurements.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')


def algebraic_check():
    rng=np.random.default_rng(SEED+999)
    w=rng.normal(size=(N,N))/np.sqrt(N)
    t=(np.arange(512)+.5)*T/512
    waves=np.exp(2j*np.pi*MODES[:,None]*t/T)
    ideal=np.exp(2j*np.pi*SHIFT[:,None]*(t/T-.5))
    signed=(-1.)**SHIFT
    mat,alpha,_=mesh_model.mesh(signed[:,None]*w*signed[None,:],0)
    basis=np.vstack((waves,1j*waves))
    ports=mesh_model.sort_port(basis,N,0.)*ideal
    out=alpha*mesh_model.combine((mat@ports)*ideal.conj(),0.)
    target=np.vstack((w.T@waves,1j*w.T@waves))
    error=float(np.max(abs(out-target)))
    assert error<1e-11
    return error


def matching_controls():
    rows=mesh_model.controls(N)
    source=HERE.parent/'round-0007/measurements.json'
    for r in json.loads(source.read_text())['rows']:
        if r.get('seed')!=SEED:
            continue
        family=r['family']
        if family not in ('grouped circular SFG','serial repeated-Hankel FWM','wrap'):
            continue
        if family.startswith('serial') and r.get('policy')!='archive_powers':
            continue
        metric='cascade_native' if family=='grouped circular SFG' else 'cascade_full'
        rows.append(dict(family=family, seed=SEED, R=N,K=N,B=r['B'],pitch_GHz=PITCH,photons_per_unit=BRIGHT,
            role='archived matched signed workload', evidence='conditional simulated fields, rails differ by family',
            source='../round-0007/measurements.json, originating in round 6', scope=r.get('scope',r.get('provenance')),
            per_layer_useful_real_MACs=r['useful_real_MACs_per_layer'],guide_visits_per_layer=r['guide_visits_per_layer'],
            installed_nonlinear_guides_at_1GHz=r.get('installed_guides_per_layer') or r.get('installed_nonlinear_guides_per_layer') or r['resources']['installed_guides_at_1gvec_s_whole_core_replication'],
            precision_metric=metric,cascade_relative_rms=r[metric]['rms'],cascade_projected_gain_db=r[metric]['projected_gain_db'],
            fresh_partial_fj_MAC=r['partial_fj_mac']))
    return rows


def optical_mesh_control(b):
    # Round 8's signed generator matches round 7 for this pilot at both B.
    source_input=mesh_model.operands(N,b,SEED,'signed')
    for ours,theirs in zip(input_model.operands(SEED,N,b,'signed'),source_input):
        np.testing.assert_equal(ours,theirs)
    r=mesh_model.trial(SEED,b,'signed','bare',calibrated=True,m=512,steps=12)
    return dict(family='reciprocal SFG/DFG spatial mesh',role='matched optical parent rerun',
        evidence='round 8 conditional finite packet model rerun with identical signed W,V,X; parent flat signal gain and unsaturated amplifier, same nominal 20 dB cap and 64 ASE modes',
        source='../round-0008/probe.py',R=N,K=N,B=b,seed=SEED,pitch_GHz=PITCH,
        photons_per_unit=BRIGHT,per_layer_useful_real_MACs=r['useful_MACs_per_layer'],
        fresh_partial_fj_MAC=r['two_layer_fresh_fj_mac'],native_outputs_per_layer=N*b,
        incoming_weights_charged=N*N*b,guide_visits_per_layer=r['guide_visits_per_layer'],
        installed_nonlinear_guides=r['installed_nonlinear_guides_per_layer'],
        pump_teeth=N,first=r['stages'][0],cascade=r['stages'][1])


def main():
    SETTINGS['lossless_I_and_Q_basis_max_abs_error']=algebraic_check()
    SETTINGS['uncertainty']='Ten independently drawn matrix pairs; one paired ASE realization per shape and case. Case and B panels share the matrix seeds. Ranges across seeds measure these samples only. Gain, section loss, pole, skew, saturation, grid refinement and dark outputs are assessed separately. Pilot calibration, when enabled, assumes noiseless in-model measurement of each bank carrier overlap at a stated skew and pole. Its phase is subtracted via the same electrodes. Pilot source, readout, and setup energy are not priced.'
    rows=matching_controls()
    for b in (1,3):
        for kind in ('wrapped','segmented'):
            rows.append(trial(SEED,b,'signed','paired pilot',kind=kind))
    save(rows)
    rows.extend(optical_mesh_control(b) for b in (1,3))
    for seed in range(SEED+100,SEED+110):
        for b in (1,3):
            for kind in ('wrapped','segmented'):
                rows.append(trial(seed,b,'IQ','independent IQ holdout',kind=kind))
            rows.append(trial(seed,b,'signed','independent real holdout'))
    for case in ('null','weak_direction'):
        rows.append(trial(SEED+99,3,case,case))
    for seed in range(SEED+200,SEED+208):
        for b in (1,3):
            for tag,kw in [('untrimmed skew',dict(calibrate=False)),('trimmed skew',dict(calibrate=True)),
                    ('stale trim',dict(calibrate=True,calibration_skew=.20,skew=.25))]:
                rows.append(trial(seed,b,'IQ',tag,**(dict(skew=.2)|kw)))
    for label,ch in [('timing skew',dict(skew=.20)),('section loss',dict(insertion=.6)),
                    ('pole drift',dict(actual_pole=60.)),('no RF pre-emphasis',dict(equalize=False)),
                    ('trimmed pole drift',dict(actual_pole=60.,calibrate=True)),
                    ('trimmed timing skew',dict(skew=.20,calibrate=True)),
                    ('saturation',dict(cap_pj=.1)),('refinement',dict(m=1024)),('deterministic',dict(noise=False))]:
        rows.append(trial(SEED,3,'signed',label,**ch))
    save(rows)

if __name__=='__main__':
    main()
