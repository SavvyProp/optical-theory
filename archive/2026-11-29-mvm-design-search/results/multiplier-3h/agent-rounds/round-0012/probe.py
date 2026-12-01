"""Timing feedback from two optical pilot lanes for the segmented EO mesh. Run with campaign Python -B, OPENBLAS_NUM_THREADS=1."""
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("segmented_parent", HERE.parent / "round-0011/probe.py")
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
mesh = p.mesh_model
N, T, SHIFT = p.N, p.T, p.SHIFT
SEED = 12112673
PORTS = {'outer': np.array([0, N-1]), 'inner': np.array([N//2-1,N//2+1]), 'middle': np.array([4,12])}
SLOPE = 2*np.pi*SHIFT/T  # rad/ps
PHOTON_PJ = p.EU/p.BRIGHT
EXTRA_DB = .15  # per pilot add/drop switch on the two monitored paths; two switches per path
DAC_PS = .005
PILOT_PHOTONS = 2400  # launched into each test port
RECEIVER_EFF = .60


@lru_cache(maxsize=4)
def basis(m):
    t = (np.arange(m)+.5)*T/m
    return np.exp(2j*np.pi*p.MODES[:,None]*t/T), np.exp(1j*SLOPE[:,None]*(t-T/2))


def ramp(delays, m):
    delays = np.asarray(delays)
    def bank(dt):
        return p.drives.__wrapped__('segmented',m,80.,80.,float(dt),.12,10)
    if delays.ndim == 0:
        return bank(delays)[0]
    return np.stack([bank(dt)[0][j] for j,dt in enumerate(delays)])


@lru_cache(maxsize=8)
def ref_overlap(m, direction, position):
    ends = PORTS[position]
    _,ideal = basis(m)
    raw = np.mean(ramp(0.,m)[ends]*ideal[ends].conj(),axis=1)
    return raw if direction == 1 else raw.conj()


def observe(seed, depth, col, direction, m, policy, launched, latency_ps, lane_ps, drift_ps, position, phase_std):
    ends = PORTS[position]
    rng = np.random.default_rng([seed,depth,col,int(direction<0),7852])
    static = direction*.20
    # Independent signed drift draws for each bank and column. Magnitude is swept externally.
    drift = rng.choice([-1,1])*rng.uniform(.75,1.25)*drift_ps
    pre = static+drift
    latency = rng.normal()*latency_ps
    lane_offsets = rng.normal(size=N)*lane_ps
    common_phase = rng.uniform(-np.pi,np.pi)
    _,ideal = basis(m)
    pilot = ramp(pre+lane_offsets,m) if lane_ps else ramp(pre,m)
    overlap = np.mean(pilot[ends]*ideal[ends].conj(),axis=1)
    if direction == -1:
        overlap = overlap.conj()
    template = ref_overlap(m,direction,position)
    loss = 10**(-(.12*abs(SHIFT[ends])+2*EXTRA_DB)/10)
    photo = launched*loss*RECEIVER_EFF
    noise = (rng.normal(size=2)+1j*rng.normal(size=2))*np.sqrt((1.+photo/(lo_photons(launched)*RECEIVER_EFF))/2)
    # Each LO is mode-matched to the ideal translated tone. A common optical phase is unknown.
    z = (np.sqrt(photo)*overlap*np.exp(1j*common_phase)+noise)*np.exp(-1j*np.angle(template))
    differential_phase=np.random.default_rng([seed,depth,col,int(direction<0),852]).normal()*phase_std
    z[0]*=np.exp(1j*differential_phase)
    delta = -np.angle(z[0]*z[1].conj())/(direction*(SLOPE[ends[0]]-SLOPE[ends[1]]))
    command = static if policy=='frozen' else delta
    command = float(np.clip(np.round(command/DAC_PS)*DAC_PS,-1.,1.))
    residual = pre+latency-command
    data = ramp(residual+lane_offsets,m) if lane_ps else ramp(residual,m)
    if direction == -1:
        data = data.conj()
    return data,dict(skew_at_pilot_ps=pre,estimated_ps=delta,command_ps=command,
                     common_residual_at_data_ps=residual,pilot_detected_photons_at_unit_overlap=photo.tolist(),
                     lane_residual_rms_ps=float(np.sqrt(np.mean((residual+lane_offsets)**2))))


def lo_photons(launched):
    return max(100000.,32.*launched)


def reference_brightness(position):
    # Var(delta t) scales as sum(1 / detected photons) / (slope difference)^2.
    def relative_variance(ports):
        loss_db=.12*abs(SHIFT[ports])+2*EXTRA_DB
        return np.sum(10**(loss_db/10))/np.ptp(SLOPE[ports])**2
    return PILOT_PHOTONS*relative_variance(PORTS[position])/relative_variance(PORTS['outer'])


def trial(seed,b,case,policy,role,*,position='inner',launched=None,latency=.005,lane=0.,drift=.065,m=512,phase_std=0.):
    ends=PORTS[position]
    if launched is None:
        launched=reference_brightness(position)
    w,v,x=p.input_model.operands(seed,N,b,case)
    waves,_=basis(m)
    y=x@waves
    target=x.copy()
    nominal=p.drives('segmented',m,80.,80.,0.,.12,10)
    loss=nominal[1].copy()
    loss[ends]*=10**(-2*EXTRA_DB/20)
    rf=nominal[2]
    stages=[]
    for depth,weight in enumerate((w,v)):
        signs=(-1.)**SHIFT/loss
        mat,alpha,capacitors=mesh.mesh(signs[:,None]*weight*signs[None,:],10)
        net=10**(-(2*.65+.04*(4*N-5)+.20)/10)
        dirs=[]
        telemetry=[]
        for direction in (1,-1):
            bank=[observe(seed,depth,c,direction,m,policy,launched,latency,lane,drift,position,phase_std) for c in range(b)]
            dirs.append(np.stack([k[0] for k in bank]))
            telemetry.append([k[1] for k in bank])
        ports=mesh.sort_port(y,N,.3)*loss[None,:,None]*dirs[0]
        port_bins=np.sum(abs(np.fft.fft(ports,axis=-1))**2,axis=(0,1))
        pre=mesh.combine((mat@ports)*dirs[1]*loss[None,:,None],.3)*np.sqrt(net)
        f=np.fft.fft(pre,axis=-1,norm='forward')
        band=(np.arange(4*N)-2*N+N//2)%m
        incident=np.sum(abs(f[:,band])**2,axis=1)*p.EU
        req=alpha**2/net
        noise_energy=len(band)*p.EU*1.58/p.BRIGHT
        gain=np.minimum(min(req,p.CAP),np.maximum(1.,(4.+noise_energy)/(incident+noise_energy)))
        var=1.58*(gain-1)/p.BRIGHT
        rng=np.random.default_rng([seed+900,depth,91])
        z=(rng.normal(size=(b,len(band),2))@np.array([1,1j]))*np.sqrt(var[:,None]/2)
        f[:,band]=f[:,band]*np.sqrt(gain[:,None])+z
        y=np.fft.ifft(f,axis=-1,norm='forward')
        target=target@weight.T
        e=p.metrics(y,target,waves)
        frac=abs(SHIFT[ends]).sum()/abs(SHIFT).sum()
        rails=dict(data_RF_drivers_and_terminations=b*2*rf['rf_wall_pj'],
                   pilot_RF_drivers_and_terminations=b*2*frac*rf['rf_wall_pj'],
                   data_waveform_DAC=b*2*rf['fixed_waveform_sample_updates']*.001,
                   pilot_waveform_DAC=b*2*frac*rf['fixed_waveform_sample_updates']*.001,
                   fresh_W=b*N*N*.001,mesh_DAC=b*(N*N+2*N)*.001,mesh_capacitors=b*capacitors,
                   data_sorter_gates=b*2*4*(N-1)*.005, pilot_add_drop_switches=b*8*2*.005,
                   pilot_light=b*4*launched*PHOTON_PJ/.25, pilot_LO=b*4*lo_photons(launched)*PHOTON_PJ/.25,
                   pilot_IQ_frontends_and_ADC=b*4*.50, estimator_and_clock_interpolators=b*2*.25,
                   recovery=float(np.sum((gain-1)*incident+len(band)*p.EU*var)/.121))
        ft=abs(np.fft.fft(y,n=4*m,axis=-1))**2
        outside=abs(np.fft.fftfreq(4*m,T/m)-(N-1)/(2*T))>3.25
        stages.append(dict(**e,bank_telemetry=telemetry,requested_recovery_db=10*np.log10(req),
                           applied_recovery_db=(10*np.log10(gain)).tolist(),
                           saturated_columns=int(sum(gain<min(req,p.CAP)-1e-9)),
                           emitted_common_bins_over_one_ppm=int(sum(port_bins>port_bins.sum()*1e-6)),
                           finite_packet_fraction_outside_6p5_THz=float(ft[:,outside].sum()/ft.sum()),
                           fresh_wall_pJ_by_rail=rails,energy_fj_mac=1000*sum(rails.values())/(N*N*b)))
    return dict(role=role,family='two-tone pilot EO mesh',position=position,policy=policy,seed=seed,B=b,case=case,
                R=N,K=N,unique_W=N*N,charged_fresh_weights=N*N*b,useful_MACs=N*N*b,native_outputs=N*b,
                data_guide_visits=30*b,pilot_only_guide_visits=4*b,installed_modulated_guides=30,
                photons_per_pilot_tone=launched,latency_jitter_rms_ps=latency,differential_pilot_phase_rms_rad=phase_std,lane_skew_rms_ps=lane,
                nominal_drift_ps=drift,grid=m,stages=stages,
                illuminated_data_electrode_visits=128*b,pilot_electrode_visits=int(2*abs(SHIFT[ends]).sum()*b),
                LO_photons_per_IQ_read=lo_photons(launched),
                optional_input_launch_pJ=float(np.sum(abs(x)**2)*p.EU/.4),
                cascade_rms=stages[-1]['full_field_rms'],fresh_fj_MAC=np.mean([s['energy_fj_mac'] for s in stages]),
                passing=all(max(s['per_column_rms'])<=.10 and max(abs(np.array(s['per_column_projected_gain_db'])))<=1
                            and s['requested_recovery_db']<=20 for s in stages))


SETTINGS=dict(evidence='Conditional coherent finite-packet simulation. No device data.', seed=SEED,
              pitch_GHz=25,frame_ps=1000,packet_ps=T,native_teeth=N,photons_per_unit=p.BRIGHT,
              pilot_launch_photons_per_tone=PILOT_PHOTONS,clock_step_ps=DAC_PS, pilot_to_data_ps=500,
              amplifier_band_teeth=64,output_cap_pJ=4,maximum_gain_db=20,
              run='OPENBLAS_NUM_THREADS=1 /home/cadmium/miniconda3/envs/decoherence/bin/python -B probe.py',
              prior='Round 11 segmented EO mesh. Its ideal one-time trim on eight pairs at B=3 passed 8/8 with 0.20 ps offsets but only 2/8 after 0.05 ps drift (round-0011/measurements.json).',
              archive='archive/2026-11-25-mvm/README.md, notes/scattering_multipliers.md and design/hankel-systems.md: serial factors must operate on the retained preceding field.',
              parent_model='round-0011/probe.py electrode ZOH/R-C response, 80 GHz pole, 0.5 ps commands, 10-bit +/-2.5 V, 2 V/pi and 0.12 dB per electrode. Round 8 finite-gate cyclic sorters and round 7 supplied operands.')
def save(rows):
    summary=[]
    for key in sorted({(r['case'],r['policy'],r['B'],r['position']) for r in rows if r['role']=='holdout'}):
        sub=[r for r in rows if r['role']=='holdout' and (r['case'],r['policy'],r['B'],r['position'])==key]
        summary.append(dict(case=key[0],policy=key[1],B=key[2],position=key[3],pairs=len(sub),passed=sum(r['passing'] for r in sub),
                       cascade_rms_median=np.median([r['cascade_rms'] for r in sub]),fresh_fj_MAC_median=np.median([r['fresh_fj_MAC'] for r in sub])))
    data=dict(settings=SETTINGS,seed=SEED,summary=summary,rows=rows,
              finding='Matched pilot experiment. First pair, frozen and tracked cascade RMS: '+', '.join('%.5f'%r['cascade_rms'] for r in rows[:2]))
    if any(r['role']=='time-grid refinement' for r in rows):
        data.update(analysis_panel(rows))
    (HERE/'measurements.json').write_text(json.dumps(data,indent=1,allow_nan=False,default=lambda x:x.item())+'\n')


def main():
    rows=[trial(SEED,1,'signed',mode,'initial paired falsifier') for mode in ('frozen','tracked')]
    save(rows)
    for seed in range(SEED+100,SEED+116):
        for b in (1,3):
            for case in ('signed','IQ'):
                for policy,position in [('frozen','inner'),('tracked','inner'),('tracked','outer')]:
                    rows.append(trial(seed,b,case,policy,'holdout',position=position))
    save(rows)
    controls_and_stress(rows)
    save(rows)
    return rows




def group_control(seed,b,target_fj):
    """Round-six ideal fold, loaded at the revised electrical budget; fit gain from W only."""
    import sys
    from scipy.optimize import brentq
    sys.path.insert(0,str(HERE.parents[3]/'models'))
    from grouped_circular import best_branches, operating_point, program, transfer
    from recirculating_circular import SLOPE_PER_PJ
    h=best_branches(N)
    w,v,x=p.input_model.operands(seed,N,b,'signed')
    cov=np.eye(N,dtype=complex)
    y=x.astype(complex)
    ideal=x.copy()
    stages=[]
    for depth,mat in enumerate((w,v)):
        a=transfer(mat,h)
        cost=8*h**2*sum(np.sum(abs(t)**2) for _,t in program(mat,h))/(.25*SLOPE_PER_PJ)
        fixed=.003*N*N
        ycov=a@cov@a.conj().T
        expected=p.EU*np.trace(ycov).real
        def price(g):
            return cost/g+fixed+((1.-1./g)*expected+N*1.58*(g-1)*PHOTON_PJ)/.121
        demand=target_fj*N*N/1000.
        g=brentq(lambda z:price(z)-demand,1.,100.)
        pre=(y@a.T)/np.sqrt(g)
        pp=p.EU*np.sum(abs(pre)**2,axis=1)
        nf=N*1.58*PHOTON_PJ
        actual=np.minimum(g,np.maximum(1.,(4.+nf)/(pp+nf)))
        var=1.58*(actual-1)/p.BRIGHT
        rng=np.random.default_rng([seed,depth,526])
        noise=(rng.normal(size=(b,N,2))@np.array([1,1j]))*np.sqrt(var[:,None]/2)
        y=pre*np.sqrt(actual[:,None])+noise
        cov=ycov+np.eye(N)*1.58*(g-1)/p.BRIGHT
        ideal=ideal@mat.T
        err=np.linalg.norm(y-ideal,axis=1)/np.linalg.norm(ideal,axis=1)
        gain=np.sum(ideal.conj()*y,axis=1)/np.sum(abs(ideal)**2,axis=1)
        rails=dict(fresh_complex_pumps=b*cost/g,incoming_W_and_pump_settings=b*fixed,
                   recovery=np.sum((actual-1)*pp+N*var*p.EU)/.121)
        stages.append(dict(native_only_rms=np.linalg.norm(y-ideal)/np.linalg.norm(ideal),per_column_rms=err.tolist(),
                    per_column_projected_gain_db=(20*np.log10(abs(gain))).tolist(),
                    requested_recovery_db=10*np.log10(g),actual_recovery_db=(10*np.log10(actual)).tolist(),
                    fresh_wall_pJ_by_rail=rails,energy_fj_mac=sum(rails.values())*1000/(N*N*b)))
    return dict(role='matched wall grouped SFG',family='grouped circular SFG',scope='conditional flat weak exchange and ideal native fold; no full continuous field, unpriced fold and translation hardware',seed=seed,
                B=b,R=N,K=N,case='signed',pitch_GHz=25,charged_fresh_weights=N*N*b,native_outputs=N*b,useful_MACs=N*N*b,guide_visits=N*b,
                resources=operating_point(N,h),stages=stages,target_fj_MAC=target_fj,fresh_fj_MAC=np.mean([s['energy_fj_mac'] for s in stages]),
                cascade_rms=stages[-1]['native_only_rms'],passing_native_only=all(max(s['per_column_rms'])<=.10 and max(abs(np.array(s['per_column_projected_gain_db'])))<=1 for s in stages))


def final_sfg_controls():
    rows=[]
    for seed in range(SEED+500,SEED+516):
        for b in (1,3):
            r=group_control(seed,b,5145.)
            r['role']='final matched wall grouped SFG'
            rows.append(r)
    return rows


def controls_and_stress(rows):
    r6=p.archived(6)
    # Standard serial reference plus its Kerr-enabled intermediate pump operating point.
    # The 260 pJ/vector point is supplied independently of every operand X.
    for seed in (SEED+100,SEED+101):
        for a,b in zip(r6.old.operands(seed,N,3,'signed'),p.input_model.operands(seed,N,3,'signed')):
            np.testing.assert_array_equal(a,b)
        targets=[dict(family='stair',role='holdout',seed=seed,B=1,first={'expected_wall_pj_per_vector':260.},
                      second={'expected_wall_pj_per_vector':260.})]
        for r in r6.serial_control(seed,targets):
            r['role']='fresh paired serial reference'
            r['pitch_GHz']=25
            r['energy_comparison']='Same brightness, frame throughput, 20 dB gain ceiling and signed W,V,X. Operated below the EO energy ceiling. No inference about an optimal high-power serial controller.'
            if r['policy']=='matched_partial_budget':
                r['policy']='Kerr enabled, 260 pJ/vector design budget per layer'
            rows.append(r)
    for seed in range(SEED+100,SEED+116):
        for b in (1,3):
            rows.append(group_control(seed,b,4748.))
    save(rows)
    for seed in range(SEED+300,SEED+308):
        for position in ('outer','inner'):
            for phase_std in (0.,.020):
                rows.append(trial(seed,3,'IQ','tracked','differential pilot phase',position=position,phase_std=phase_std))
        for name,kwargs in [('lane-dependent drift',dict(lane=.06)),('stale pilot from latency',dict(latency=.060)),
                            ('insufficient pilot photons',dict(launched=PILOT_PHOTONS))]:
            rows.append(trial(seed,3,'IQ','tracked',name,**kwargs))
        for case in ('null','weak_direction'):
            rows.append(trial(seed,3,case,'tracked','cancellation stress'))
    for seed in range(SEED+500,SEED+516):
        for b in (1,3):
            for pos,mode in [('middle','tracked'),('middle','frozen'),('outer','tracked')]:
                for case in ('signed','IQ'):
                    rows.append(trial(seed,b,case,mode,'final locked validation',position=pos,phase_std=.020))
    rows.extend(final_sfg_controls())
    for m in (256,512,1024):
        rows.append(trial(SEED+100,3,'signed','tracked','time-grid refinement',m=m))




SETTINGS.update(
    workload='W,V independent dense real Normal(0,1/16) entries. X has independent bounded real columns; IQ stress uses independent bounded real/imaginary components. Same W,V for all policies, cases and B within seed. No fit to X, V(WX), or holdout errors. Full first optical waveform enters V. Ideal references are the unscaled complex W X and V W X. Weak-direction stress aligns one column with the smallest right singular vector of W. Row-null stress cancels the first row exactly.',
    schedule='One 40 ps pilot and one 40 ps data packet per 1 ns vector frame, fired 500 ps apart; each RF waveform lasts 64 ps including guard. Only the two pilot lanes in each bank replay during calibration; all active lanes fire on data. Feed-forward clock command must be ready before data, and the output bank has a local pilot independent of W. One pipeline bank per layer. Every column reissues all W, actuator controls, pilot, LO and data waveforms. B=3 takes three frames. No W reuse or simultaneous-column credit.',
    matrix_compiler='Sort j=0..15 by finite-gate cyclic Fourier delays. Translate j to mode 8 with |8-j| reset-free phase electrodes; reverse after the spatial mesh. Each fresh W sets two signed Givens meshes and 16 singular-value attenuators through a real SVD of W corrected on both sides for optical insertion and (-1)^(8-j). Divide by spectral norm as necessary, and request one restoring gain from this scale. Cascaded target phases are absolute. Pilot program is fixed by lane indices, independent of W. No weight-pump teeth.',
    pilot_hardware='Two switched optical test lanes per bank. Inject phase-locked tones at their input frequencies, drive the two real translator lanes, then drop both outputs into matched complex heterodyne receivers. For the inner pair these are modes 7 and 9 in opposite directions to/from carrier 8. The up-bank LOs are at carrier 8 on distinct spatial ports. Down-bank LOs use native teeth on one common coherent reference. Switches on the two monitored data paths each add 0.15 dB. Two switches per monitored lane and two switches per pilot tone in the launch-to-detector loss model. Per bank subtract calibrated static phase difference, estimate delay from the two optical phases divided by slope difference, then adjust the common electrical launch clock on a 5 fs grid over +/-1 ps. Exact stable factory reference template assumed; no run-time oracle. The wider pilot aperture uses modes 0 and 15.',
    readout_model='Conditional shot-noise-limited coherent receiver: 60% effective detection, independent complex Gaussian noise with total variance 1+signal/LO at each port, independent of signal phase; calibrated differential path, arbitrary common LO phase. Detector/ADC headroom, timing and differential path stability remain unverified. LO is max(100000,32 times launched signal photons) per receiver, 25% wall efficiency for tones and LOs. Assume 0.50 pJ per complex read including front end+ADCs, 0.25 pJ per estimator and clock interpolator each frame. Fixed-rail cost of live/frozen timing control identical. Fixed absolute timing interpolators and sample-hold implementation hypothetical.',
    drift_model='Factory timing offsets +0.20/-0.20 ps. Each bank and frame independently wanders in either direction by U(0.75,1.25) times 65 fs. RF pilot and data share the bank clock; 5 fs additional Gaussian motion over the 500 ps pilot-to-data interval in the main panel. Exact common drift across lanes in main panel. Separate stresses change independent per-lane skew, intervening jitter, or pilot differential reference phase. They leave the limits visible.',
    energy='Fresh wall pJ per layer, summed over B frames, divided by 256B. Two layers averaged; two-layer useful count 512B. 50-ohm matched source/load drivers, 40% RF efficiency, 1 fJ per active DAC sample, 1 fJ per real incoming W, separate mesh DAC and capacitor writes, 5 fJ per switch edge. Input launch may be added once, not on the layer-to-layer link. Data ASE assumes phase-insensitive gain with nsp=1.58 over 64 temporal Fourier modes, net efficiency 12.1%, 20 dB limit, 4 pJ output cap. Other frequencies pass at unity. Target link gain 0 dB. No run-time data receiver/writer. Main control frozen at its correct factory skew has the same two pilot pulses, shot noise, estimator and clock electronics. This isolates using the timing information. A pilot-free parent has a smaller absolute bill.',
    comparison='Common energy and precision test: identical hardware with frozen vs live command, exact same pilot/LO energy, common inputs/noise and <=10% full-field RMS, +/-1 dB projected gain per column in BOTH layers, <=20 dB requested recovery. Report small realized differences in signal recovery. Equal-precision second test: inner vs outer with signal photons scaled by sum(1/transmission)/(slope separation)^2, analytic timing variance matched before holdout tests. Lower pilot RF cost is priced, also the brighter LO. Grouped SFG retuned for 4748 fJ/MAC expected wall cost using isotropic input covariance (and the independently known previous W for stage 2); actual loaded rails and native-only precision recorded. Serial control at archive powers and at 260 pJ/vector expected wall with Kerr using round 6 solver. No claim of equal realized serial expenditure.',
    inventory_per_layer=dict(modulated_data_guides=30,translation_electrodes=128,real_mesh_mixing_cells=240,mesh_singular_attenuators=16,mesh_sign_controls=32,cyclic_sorter_networks=2,sorter_delay_arms=30,sorter_switches=60,recovery_amplifiers=1,added_pilot_injection_and_drop_switches=8,added_IQ_receivers=4,added_LO_ports=4,added_pilot_launch_ports=4,added_bank_clock_estimator_and_interpolator=2,frame_rate_GHz=1.,useful_GMAC_s_per_installed_translation_guide=256/30,inner_pilot_electrode_visits_per_vector=4,outer_pilot_electrode_visits_per_vector=30,data_electrode_visits_per_vector=128,data_translation_guide_visits_per_vector=30,pilot_guide_visits_per_vector=4,nonlinear_guides=0,outputs_per_vector=16),
    spectral_budget=dict(native_source_and_output_teeth=16,native_pitch_GHz=25,native_center_span_THz=.375,source_limit_THz=6.5,passes_tooth_ceilings=[64,128,256,516],nonlinear_weight_pump_teeth=0,nonlinear_idler_teeth=0,pilot_and_LO_source_teeth_new=0,common_ideal_output_carrier=8,EO_sideband_accounting='30 intended data translations plus four pilot translations per vector. EO harmonics and packet skirts have no finite hard count. Rows give common-bin count above 1 ppm and zero-padded output spectral leakage at the simulated bandwidth. Pilot reads, harmonics, and out-of-band light earn zero useful MACs.'),
    omissions='No measured hardware. Unpriced SVD/compile and weight transport beyond the asserted digital interface; finite matrix word encoding, static bias, tuning, cooling, idle rails, electrical/optical clock or comb locks/distribution, timing reference generation, factory reference calibration, excess wiring and optical losses, detector thermal noise/saturation and ADC quantization, dark-port leakage, guard memory, differential LO dispersion and switch-induced phase. Data launch reported separately. No additional per-pulse calibration assumed beyond four billed pilot measurements; unmonitored lane errors can invalidate timing estimates. Bank-level per-column hardware must sustain 1 GHz. Energy and uncertainty conditional on these assumptions.',
    uncertainty='16 independent unseen matrix pairs, shared across B, input type and policies; one paired ASE and pilot-noise realization per trial. Within each B/case, paired bootstrap over the 16 pairs (5000 draws); do not pool the four overlapping panels. Pass-fraction uncertainty via Wilson interval. Additional stresses use eight further independent pairs. Model parameter uncertainty is separate.')


def analysis_panel(rows):
    paired=[]
    for case in ('signed','IQ'):
        for b in (1,3):
            panel=[r for r in rows if r['role']=='holdout' and r['B']==b and r['case']==case]
            def values(policy,pos,k):
                return np.array([r[k] for r in panel if r['policy']==policy and r['position']==pos])
            inner=values('tracked','inner','cascade_rms')
            outer=values('tracked','outer','cascade_rms')
            frozen=values('frozen','inner','cascade_rms')
            ie=values('tracked','inner','fresh_fj_MAC')
            fe=values('frozen','inner','fresh_fj_MAC')
            oe=values('tracked','outer','fresh_fj_MAC')
            boot=np.random.default_rng(571).integers(len(inner),size=(5000,len(inner)))
            def ci(x):
                return np.quantile(x[boot].mean(axis=1),[.025,.975]).tolist()
            def wilson(count,n):
                z=1.959964
                prop=count/n
                center=(prop+z*z/(2*n))/(1+z*z/n)
                delta=z*np.sqrt(prop*(1-prop)/n+z*z/(4*n*n))/(1+z*z/n)
                return [max(0,center-delta),min(1,center+delta)]
            rr=[r for r in panel if r['position']=='inner' and r['policy']=='tracked']
            stages=[s for r in rr for s in r['stages']]
            paired.append(dict(B=b,case=case,pairs=len(rr),inner_passes=sum(r['passing'] for r in rr),
                inner_pass_fraction_Wilson95=wilson(sum(r['passing'] for r in rr),len(rr)),
                inner_minus_outer_mean_RMS=float(np.mean(inner-outer)),paired_mean_RMS_difference_inner_outer_CI95=ci(inner-outer),
                inner_minus_outer_mean_fj_MAC=np.mean(ie-oe),paired_mean_RMS_difference_track_freeze_CI95=ci(inner-frozen),
                max_abs_paired_cost_difference_frozen_tracked_fJ_MAC=max(abs(ie-fe)),
                inner_worst_full_column_rms=max(max(s['per_column_rms']) for s in stages),
                projected_db_min_max=[min(min(s['per_column_projected_gain_db']) for s in stages),max(max(s['per_column_projected_gain_db']) for s in stages)],
                recovery_db_range=[min(min(s['applied_recovery_db']) for s in stages),max(max(s['applied_recovery_db']) for s in stages)]))
    stress=[]
    keys={(r['role'],r.get('position'),r.get('case'),r.get('differential_pilot_phase_rms_rad',0),r.get('B')) for r in rows if r['role'] in ('cancellation stress','differential pilot phase','lane-dependent drift','stale pilot from latency','insufficient pilot photons','matched wall grouped SFG','final matched wall grouped SFG')}
    for role,pos,case,ph,b in sorted(keys):
        sub=[r for r in rows if (r['role'],r.get('position'),r.get('case'),r.get('differential_pilot_phase_rms_rad',0),r.get('B'))==(role,pos,case,ph,b)]
        stress.append(dict(role=role,position=pos,case=case,phase_rms=ph,B=b,n=len(sub),passed=sum(r.get('passing',r.get('passing_native_only',False)) for r in sub),median_rms=np.median([r['cascade_rms'] for r in sub]),max_single_column_rms=max(max(r['stages'][-1]['per_column_rms']) for r in sub)))
    final=[]
    for case in ('IQ','signed'):
        for b in (1,3):
            sub=[r for r in rows if r['role']=='final locked validation' and r['case']==case and r['B']==b]
            for pos,mode in [('middle','tracked'),('middle','frozen'),('outer','tracked')]:
                sel=[r for r in sub if r['position']==pos and r['policy']==mode]
                mid=[r for r in sub if r['position']=='middle' and r['policy']=='tracked']
                d=np.array([r['cascade_rms']-t['cascade_rms'] for r,t in zip(mid,sel)])
                bs=np.random.default_rng(939).choice(d,(5000,len(d))).mean(axis=1)
                stages=[st for r in sel for st in r['stages']]
                final.append(dict(case=case,B=b,position=pos,policy=mode,n=len(sel),passed=sum(r['passing'] for r in sel),
                     median_cascade_rms=np.median([r['cascade_rms'] for r in sel]),median_fj_MAC=np.median([r['fresh_fj_MAC'] for r in sel]),
                     max_absolute_fj_MAC_difference_vs_middle_tracked=max(abs(r['fresh_fj_MAC']-t['fresh_fj_MAC']) for r,t in zip(mid,sel)),
                     mean_paired_RMS_difference_middle_tracked_minus_this_95CI=np.quantile(bs,[.025,.975]).tolist(),
                     gain_db_range=[min(min(t['per_column_projected_gain_db']) for t in stages),max(max(t['per_column_projected_gain_db']) for t in stages)],
                     applied_recovery_db_range=[min(min(t['applied_recovery_db']) for t in stages),max(max(t['applied_recovery_db']) for t in stages)]))
    return dict(final_validation=final,paired_comparisons=paired,stress_summary=stress,finding='On 16 unseen matrix pairs, for both B values and both input types, live inner-pilot feedback passed all full-field and gain tests. Injected differential phase then defeated that narrow aperture. See final_validation for the locked intermediate-spacing design on 16 new pairs with 20 mrad reference noise.')


SETTINGS['final_design']='After the inner-pair reference-phase stress, lock modes 4 and 12: +/-4 shifts, eight-shift timing lever, 16 electrode visits over the two pilot banks per vector. Set tone photons from the same shot-precision formula. Test on a disjoint panel of 16 pairs at 20 mrad differential pilot noise with B=1,3 in real and IQ. Frozen and tracked middle designs use identical hardware. Outer remains a second precision/energy comparison. All panels share the same data aperture and matrix compiler.'
if __name__=='__main__':
    main()
