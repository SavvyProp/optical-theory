"""Segmented intermodal Bragg scattering, with an idler-only spectral phase flip.
Run: OPENBLAS_NUM_THREADS=1 /home/cadmium/miniconda3/envs/decoherence/bin/python -B probe.py
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
OUT = HERE / 'measurements.json'
SEED = 26112604
BRIGHT = 60000
PITCH = 25.
H = 6.62607015e-34
C = 299792458.
HP = H*C/1550e-9*1e12
HS = H*C/1540e-9*1e12
TI, TO = .8, .8
ETA_P, ETA_A, ETA_D = .25, .121, .4
ANGLE = 1.05
LIMIT = 100.
CAPS = (64, 128, 256, 516)


def rel(value, target):
    return float(np.linalg.norm(value-target)/max(np.linalg.norm(target),1e-25))


def field(y,t):
    g = np.vdot(t,y)/max(np.vdot(t,t).real,1e-30)
    delta = y-t
    return dict(relative_rms=rel(y,t),rms_i=float(np.sqrt(np.mean(delta.real**2))),
                rms_q=float(np.sqrt(np.mean(delta.imag**2))),projected_gain_real=float(g.real),
                projected_gain_imag=float(g.imag),projected_gain_db=float(20*np.log10(max(abs(g),1e-25))),
                residual_orthogonal_to_target_rms=float(np.linalg.norm(y-g*t)/max(np.linalg.norm(t),1e-25)))


def fft_size(n, oversample):
    return 1 << (oversample*n-1).bit_length()


def rhs(a, kerr):
    s,i,p,q = a
    rate = np.stack((p.conj()*q*i, p*q.conj()*s, s.conj()*q*i, s*p*i.conj()))
    if kerr:
        power = abs(a)**2
        rate += kerr*(power.sum(axis=0)-.5*power)*a
    return (-.5j*np.pi)*rate


def layer(w,x, *, flips=4, kick=True, loss=.12, ring=.12, kerr=0., unit=.30,
          over=8, steps=32, noise_rng=None,repeats=1,frame=1,calibrate=False,pilot=False):
    r,k = w.shape
    b = x.shape[1]
    n = fft_size(k,over)
    # Each cell uses a local idler and shaped-pump origin at its output row.
    # All output rows then already have their assigned native optical frequency.
    norm = np.linalg.norm(w,axis=1)
    fro = np.linalg.norm(norm)
    split = (norm/fro)**2 if fro else np.ones(r)/r
    direction = w / np.where(norm>0,norm,1)[:,None]
    kick_power = 10**(-loss/10)
    # Symmetric equal-area toggling: half sections at the two ends.
    lengths = np.ones(flips+1)
    if flips:
        lengths[[0,-1]] = .5
    lengths /= lengths.sum()
    pump_area = lengths @ kick_power**np.arange(flips+1)
    launch = ANGLE/(np.pi/2*pump_area)
    photons0 = .5*unit/HP
    envelope = np.zeros((4,r,b,n),complex)
    assert frame>=repeats>=1
    drive = direction[:,None,:]*1e-3 if pilot else x.T
    envelope[0,:,:,:k] = (np.sqrt(BRIGHT*TI/photons0*split/repeats)[:,None,None]*drive)
    envelope[2,:,:,(-np.arange(k))%n] = (np.sqrt(launch)*direction.T)[:,:,None]
    envelope[3,:,:,0] = np.sqrt(launch)
    a = np.fft.ifft(envelope,axis=-1)*n
    # Finite records launch a contiguous train followed by guard time.
    # The larger DFT resolves the phase plate between native comb teeth.
    if frame>1:
        native = a
        a = np.zeros((*native.shape[:-1],n*frame),complex)
        a[...,:repeats*n] = np.tile(native,repeats)
    bins = n*frame
    base_power = np.mean(abs(a)**2,axis=-1)*frame
    d = np.fft.fftfreq(bins)*n
    plate = -np.ones(bins,complex)
    if ring:
        plate = -(d+1j*ring)/(d-1j*ring)
    plate[0] = 1.
    max_mr = 0.
    max_edge = 0.
    peak_ghost = 0.
    for section,length in enumerate(lengths):
        num = max(1,int(np.ceil(steps*length)))
        dt = length/num
        for _ in range(num):
            h1 = rhs(a,kerr)
            h2 = rhs(a+.5*dt*h1,kerr)
            h3 = rhs(a+.5*dt*h2,kerr)
            h4 = rhs(a+dt*h3,kerr)
            a += (dt/6)*(h1+2*h2+2*h3+h4)
        spec = np.fft.fft(a,axis=-1)/bins
        pw = (abs(spec)**2).sum(axis=-1)*frame
        prev = base_power*kick_power**section
        for u,v in ((0,1),(2,1),(2,3)):
            max_mr = max(max_mr,float(np.max(abs((pw[u]+pw[v])-(prev[u]+prev[v]))/
                                               np.maximum(prev[u]+prev[v],1e-18))))
        edge = abs(d)>=.45*n
        max_edge = max(max_edge,float(np.max((abs(spec[...,edge])**2).sum(axis=-1)*frame /
                    np.maximum(pw,1e-25))))
        # Projection onto the rectangular output waveform at the row's own carrier.
        chosen = np.mean(a[1,...,:repeats*n],axis=-1)*np.sqrt(repeats)
        peak_ghost = max(peak_ghost,float(np.sum(pw[1]-abs(chosen)**2)/
                                          max(np.sum(prev[0]),1e-20)))
        if section<flips:
            if kick:
                spec[1] *= plate
            a = np.fft.ifft(spec,axis=-1)*(bins*np.sqrt(kick_power))
    # Fixed sign and gain from the ideal echo, without fitting X or its output.
    req = fro**2/(TI*TO*kick_power**flips*np.sin(ANGLE)**2)
    pre = 1j*chosen*np.sqrt(TO*photons0/BRIGHT)
    if pilot:
        return np.divide(pre[:,0],1e-3*norm,out=np.ones(r,complex),where=norm>0)
    desired = np.full(r,req)
    phase = np.zeros(r)
    if calibrate:
        slope=layer(w,np.zeros((k,1)),flips=flips,kick=kick,loss=loss,ring=ring,kerr=kerr,unit=unit,
                     over=over,steps=steps,repeats=repeats,frame=frame,pilot=True)
        desired = 1/np.maximum(abs(slope),1e-20)**2
        phase = -np.angle(slope)
    effective = np.minimum(desired,LIMIT)
    gain = float(max(1.,np.max(effective)))
    pre = (np.sqrt(effective/gain)*np.exp(1j*phase))[:,None]*pre
    y = np.sqrt(gain)*pre
    noise_var = 1.58*max(0.,gain-1)/BRIGHT
    if noise_rng is not None:
        y += np.sqrt(noise_var/2)*(noise_rng.normal(size=y.shape)+1j*noise_rng.normal(size=y.shape))
    den = r*k*b
    extra = np.sum(abs(pre)**2)*BRIGHT*HS*max(0.,gain-1) + r*b*noise_var*BRIGHT*HS
    rails = dict(shaped_pump=r*b*.5*unit*launch*repeats/ETA_P, mono_reference=r*b*.5*unit*launch*repeats/ETA_P,
                 terminal_amp_signal_and_inband_ASE=extra/ETA_A, weight_setting=r*k*b*.001)
    # Uniform energy cost for launch of all branches, including zero-norm rows (conservative).
    precision = dict(required_terminal_gain_db=float(10*np.log10(max(desired.max(),1e-25))),
                     applied_terminal_gain_db=float(10*np.log10(gain)),
                     rows_exceeding_gain_limit=int(np.sum(desired>LIMIT)),
                     intermediate_amp_count=0,stage_added_noise_rms_units=float(np.sqrt(noise_var)))
    residual = np.maximum(0,pw[1]-abs(chosen)**2)
    stats = dict(**precision,energy_wall_pj={s:float(z) for s,z in rails.items()},
        fresh_fj_mac=float(sum(rails.values())*1000/den),
        input_comb_wall_fj_mac_if_generated_here=float(np.sum(abs(x)**2)*BRIGHT*HS/ETA_D*1000/den),
        incident_data_optical_pj=float(np.sum(abs(x)**2)*BRIGHT*HS),
        output_optical_pj=float(np.sum(abs(y)**2)*BRIGHT*HS),
        selected_fraction_of_final_idler=float(np.sum(abs(chosen)**2)/max(pw[1].sum(),1e-25)),
        final_unwanted_idler_photons=float(residual.sum()*photons0),
        final_selected_idler_photons=float(np.sum(abs(chosen)**2)*photons0),
        peak_section_end_unwanted_fraction_of_data=peak_ghost, max_relative_manley_rowe_residual=max_mr,
        max_guard_edge_energy_fraction=max_edge,
        max_depletion_vs_passive_shaped_pump=float(np.max(1-pw[2]/np.maximum(prev[2],1e-25))),
        final_reference_outside_launch_mode_fraction=float(np.sum(np.maximum(0,pw[3]-
            repeats*abs(np.mean(a[3,...,:repeats*n],axis=-1))**2))/pw[3].sum()),
        final_ghost_signal_photons=float(np.maximum(0,pw[0]-
            np.sum(abs(np.fft.fft(a[0,...,:repeats*n].reshape(r,b,repeats,n).mean(axis=-2),axis=-1)[...,:k]/n)**2,
                   axis=-1)*repeats).sum()*photons0),
        fresh_optical_pj_per_pump_per_row=float(.5*unit*launch*repeats))
    return y,stats


def data(seed,r,k,b,case):
    rng = np.random.default_rng(np.random.SeedSequence([seed,r,k]))
    w = rng.normal(size=(r,k))
    v = rng.normal(size=(k,r))
    w /= np.linalg.norm(w,axis=1,keepdims=True)
    v /= np.linalg.norm(v,axis=1,keepdims=True)
    if case=='archive_pair':
        assert r==k==8
        w,v=np.random.default_rng(np.random.SeedSequence([261126,k])).normal(size=(2,k,k))
        w /= np.linalg.norm(w,axis=1,keepdims=True)
        v /= np.linalg.norm(v,axis=1,keepdims=True)
    if case=='unequal':
        w *= np.linspace(.3,1.5,r)[:,None]
        v *= np.linspace(1.4,.4,k)[:,None]
    x = rng.uniform(-np.sqrt(3),np.sqrt(3),(b,k)).T
    if case in ('complex','unequal'):
        x = (x+1j*rng.uniform(-np.sqrt(3),np.sqrt(3),(b,k)).T)/np.sqrt(2)
    if case=='null':
        x -= np.outer(w[0],w[0]@x)
        x *= np.sqrt(3)/np.max(abs(x),axis=0)
    if case=='crest':
        x[:,0] = np.sign(w[0])*np.sqrt(3)
    if case=='basis':
        x = np.concatenate((np.eye(k),1j*np.eye(k)),axis=1)
    return w,v,x


def trial(seed=SEED,r=16,k=16,b=1,case='signed',sample_noise=False,**opts):
    w,v,x = data(seed,r,k,b,case)
    b = x.shape[1]
    rng = np.random.default_rng(seed+500) if sample_noise else None
    y,one = layer(w,x,noise_rng=rng,**opts)
    z,two = layer(v,y,noise_rng=rng,**opts)
    f = opts.get('flips',4)
    nmac = r*k*b
    freqs = range(-(k-1),r) # Union of programmed offsets, including reference zero.
    union = len(freqs)
    return dict(family='segmented BS-FWM' if opts.get('kick',True) and f else 'uniform BS-FWM control',
        seed=seed,R=r,K=k,B=b,useful_real_macs=nmac,case=case,with_sampled_ASE=sample_noise,options=opts,
        fresh_weight_values=r*k, fresh_weight_settings_with_cold_replay=r*k*b,output_complex_values=r*b,
        useful_row_interactions=r*b,nonlinear_section_visits=r*(f+1)*b, installed_nonlinear_sections_full_rate=r*(f+1),
        installed_row_paths=r, installed_idler_phase_elements=r*f, installed_single_tooth_drop_filters=r,
        installed_weight_shapers=r,installed_terminal_comb_amplifiers=1,
        useful_MAC_s_per_installed_section_at_1Gvector_s=float(r*k*1e9/(r*(f+1))),
        weight_teeth_per_row=k,reference_tones_per_row=1,all_source_frequency_positions=union,
        all_source_span_thz=(union-1)*PITCH/1000,cap_pass_global_positions={str(c):union<=c and (union-1)*PITCH<=6500 for c in CAPS},
        first_order_idler_teeth_per_row=2*k-1,first_order_idler_span_per_row_thz=(2*k-2)*PITCH/1000,
        all_row_first_order_idler_union_teeth=r+2*k-2,first_order_signal_weight_paths=r*k*k*b,
        first_order_paths_at_collected_teeth=nmac,native_output_teeth=r,pitch_ghz=PITCH,
        packet_duration_ps=40*opts.get('repeats',1),fft_frame_ps=40*opts.get('frame',1),
        temporal_copies_per_vector=opts.get('repeats',1),
        first_layer_time_bin_combiner_input_ports_per_row=opts.get('repeats',1),
        installed_row_phase_attenuation_trims=r if opts.get('calibrate') else 0,
        incoming_dense_bits_if_8_bit=r*k*8,
        useful_macs_per_section_visit=k/(f+1),serial_column_frames=b,
        first=one,second=two,first_field=field(y,w@x),cascade_field=field(z,v@(w@x)),
        near_zero_target_row_abs_error=float(np.max(abs((y-w@x)[0]))) if case=='null' else None,
        fresh_two_layer_fj_per_useful_mac=(one['fresh_fj_mac']+two['fresh_fj_mac'])/2)


def controls():
    path=REPO/'results/native-width-comparison/round-001/scaling.json'
    arc=json.loads(path.read_text())
    out=[]
    for entry in arc['widths']:
        n=entry['width']
        if n not in (8,16,32,128):
            continue
        for family in ('serial_fwm_balanced','sfg_grouped'):
            obj=entry[family]
            item=obj if family=='serial_fwm_balanced' else obj['1']
            res=item.get('resources',entry['sfg_grouped_resources'])
            out.append(dict(family=family,R=n,K=n,B=1,useful_real_macs=n*n,native_pitch_ghz=PITCH,
                conditional_fj_mac=item['electrical_fj_mac'],numerical_source=str(path.relative_to(REPO)),
                **res,ledger=item,evidence='Balanced unitary factors' if family=='serial_fwm_balanced' else
                'Grouped circular SFG 1x slope; analytical, nominal 0 dB; same external brightness and rate.'))
    for j,item in enumerate(arc['matched_supplied_dense_fwm']['matrices']):
        out.append(dict(family='serial_fwm_supplied_dense',R=8,K=8,B=1,useful_real_macs=64,
            pitch_ghz=PITCH,seed=261126,matrix_index=j,conditional_fj_mac=item['fwm_electrical_fj_mac'],
            numerical_source=str(path.relative_to(REPO)),matched_trial_case='archive_pair',ledger=item))
    return out


def analytic_check():
    # Unloaded, constant P=Q=1, one matched signal tooth. The conjugate BS
    # sign or an incorrect complex input convention breaks this comparison.
    z=np.array([1e-5*(1+2j),0j,1.+0j,1.+0j])
    start=z[0]
    dz=.7/80
    for _ in range(80):
        a=rhs(z,0.)
        b=rhs(z+dz*a/2,0.)
        c=rhs(z+dz*b/2,0.)
        d=rhs(z+dz*c,0.)
        z+=(dz/6)*(a+2*b+2*c+d)
    expected=start*np.array([np.cos(.7*np.pi/2),-1j*np.sin(.7*np.pi/2)])
    err=rel(z[:2],expected)
    assert err<1e-8
    return dict(single_tone_complex_rotation_relative_error=err)


def save(rows):
    panel=[]
    for b in (1,3):
        pool=[x for x in rows if x.get('panel') and x['B']==b]
        if pool:
            panel.append(dict(B=b,count=len(pool),cascade_rms_min_median_max=np.quantile(
                [x['cascade_field']['relative_rms'] for x in pool],[0,.5,1]).tolist(),
                first_rms_min_median_max=np.quantile([x['first_field']['relative_rms'] for x in pool],[0,.5,1]).tolist(),
                mean_two_layer_fj_mac=float(np.mean([x['fresh_two_layer_fj_per_useful_mac'] for x in pool]))))
    OUT.write_text(json.dumps(dict(settings=dict(seed=SEED,native_pitch_ghz=PITCH,photons_per_unit=BRIGHT,
        pi2_total_delivered_two_pump_pj=.30,launch_and_output_power_transmission=[TI,TO],
        angle_radians=ANGLE,packet_ps=40,noise_spontaneous_factor=1.58,wall_to_pump=ETA_P,
        amp_efficiency=ETA_A,data_efficiency=ETA_D,terminal_power_gain_cap_db=20,
        evidence='Conditional four-envelope classical coupled-mode simulation; no built guide, measured selectivity or end-to-end energy claim.',
        default_options=dict(flips=4,kick=True,loss=.12,ring=.12,kerr=0.,unit=.30,over=8,steps=32,repeats=1,frame=1,calibrate=False),
        price='Wall pJ for two fresh controls per row per column at .25 delivery efficiency, 1 fJ per real setting (assumption), terminal gain at .121 including in-band spontaneous light. External native comb supplied; its optional generation rail is separate. No in-core receiver, LO or electrical data writer. W is supplied numerically. B columns take B one-ns frames and reload W light every frame. Simultaneous B columns require B independent banks.',
        topology='Spatially fan input to R paths with power proportional to squared row norm. Separate guided pump modes P,Q share a 1550 nm carrier. Separate guided data modes S,I share a 1540 nm carrier. A shaped P tone at offset (r-k)*25 GHz with Q at 0 couples S_k to I_r without conjugating the signal. Output drop, mode converter and lossless WDM multiplexer return native comb in its original spatial mode. Pump shaping and idler phase filter must be mode-selective; target loaded native gain is one. One phase-locked fanout reference source supplies all R separately priced packets. No intermediate amplifier.',
        propagation='For resonant term s*p*i_conj*q_conj+h.c. propagate all four complex periodic envelopes by RK4 between masks. Also test scalar SPM and XPM: relative to exchange coefficient, SPM=.5*lambda and XPM=lambda on each other field. Matched equal group velocities and constant modal overlap over simulated bands. Dimensionless photon units calibrated from two balanced flat pumps for one pi/2 rotation. Segments sum to one original guide length. All four rails suffer the declared dB loss per interstage connection; pump area is pre-emphasized once at entry. Both pumps distort and deplete. The filter acts on the idler only.',
        packet='frame=1 is an infinite 25-GHz-periodic screening control. Finite tests time-gate all launched envelopes, allow ring transients through the silent guard, sample on a fine frequency grid and project once at the end onto the normalized rectangular output mode. An ideal switched temporal splitter/delay tree makes M coherent repeats at fixed total signal photons. Its reciprocal and row mode sorter return a 40 ps output. Pumps keep their instantaneous power through M repeats and cost M times more. Ring HWHM is ring*25 GHz. DFT guard represents identical frames repeating; longer-guard checks bound wraparound in these tests. Actual independent packet transitions, finite sorter rejection and clock jitter unverified.',
        gain='No output fitting. Optional per-row scalar phase and attenuation come from model-propagating a weak input proportional to that supplied row. Applied at each row drop followed by one common phase-insensitive amplifier capped at 20 dB. First measured complex output including I,Q and ASE if enabled is the second input. Orthogonal rejected light terminates at a sorter dump. The amp ASE model is circular Gaussian with mean 1.58*(G-1) photons per mode. Optical input coherent-state readout, excess amplifier noise and saturation are open.',
        spectral='Global programmed P positions run from -(K-1) through R-1. Q consumes a separately powered spatial mode at an already occupied frequency. A row needs K programmable tones plus one reference port. Caps 64/128/256/516 and 6.5 THz apply to discrete programmed centers; finite rectangular carving has spectral skirts outside those centers. Raw first-order idler counts are carrier centers; propagation includes repeated conversion and spectral broadening. Source window is not a demonstrated hard bandlimit.',
        hardware='Per stage counts use one fully unrolled R-path bank at 1 Gvector/s for 40–480 ps packets. R signal and reference branches, R shaped inputs, R temporal mode collectors, one R-channel native multiplexer, one broadband amplifier, one temporal extender with M-way delay/switching when M>1 and M-way compression per collected row. Each row has flips+1 nonlinear sections and flips idler-only phase plates with mode-selective routing. Two physically cascaded independent layers add both banks. Rates are conditional on optical reset, pump programming and GHz switching.',
        omitted='Phase lock, DMA, numerical compilation and calibration, shaper electronics above assumed 1 fJ/value, time-bin switches, delay excess loss, row trims, ring stabilization and group-delay mismatch, mode sorters and pumps outside the four modeled mode families, spontaneous FWM, pump noise, out-of-band ASE, amplifier compression/bias and thermal management. Kerr overlap, attenuation, launch efficiency and pi/2 energy are sensitivities. No wall-plug total.',
        prior=['archive/2026-11-25-mvm/notes/scattering_multipliers.md (66-pass FWM)', 'semantic/dfg-fwm/007.json (dispersion-selected BS)','semantic/dfg-fwm/009.json (shared-idler DFG includes raw emissions)','agent-rounds/round-0003/probe.py and measurements.json (longer packet increases pump price and accumulated noise)','results/native-width-comparison/round-001/scaling.json'],
        guard_note='Pseudospectral fast time. frame and over independently control guard duration and samples per native period.'),
        finding='Four spectral phase flips recover an almost ideal row on an infinite comb. A causal resonator misrotates a single isolated packet. Longer packets and weight-dependent row calibration recover part of the gain and precision at substantially higher fresh pump cost. Uncompensated scalar Kerr remains a falsifier.',
        checks=analytic_check(),seed_panel=panel,rows=rows),indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    rows = [trial(flips=0),trial(flips=4),trial(b=3,case='complex',flips=4)]
    save(rows)
    rows += controls()
    opt=dict(flips=2,repeats=12,frame=25,ring=.35,kerr=.1,calibrate=True,over=4,steps=32)
    for change in [dict(flips=4,kick=False),dict(flips=4,frame=25,ring=.12),
                   dict(flips=4,frame=25,ring=.35,repeats=4),
                   opt,dict(opt,kerr=1),dict(opt,kick=False),dict(opt,calibrate=False),
                   dict(opt,repeats=4),dict(opt,unit=.03),dict(opt,unit=1.),
                   dict(opt,loss=.5),dict(opt,over=8,steps=64),dict(opt,frame=50),
                   dict(opt,kerr=1,over=12,steps=96)]:
        rows.append(trial(case='complex',**change))
    save(rows)
    for seed in range(SEED,SEED+3):
        for b in (1,3):
            row=trial(seed=seed,b=b,case='signed',sample_noise=True,**opt)
            row['panel']=True
            rows.append(row)
        save(rows)
    for r,k,b,case in [(8,8,1,'archive_pair'),(8,8,3,'basis'),(11,7,3,'unequal'),
                        (16,16,3,'complex'),(16,16,1,'null'),(16,16,1,'crest'),(32,32,1,'signed')]:
        rows.append(trial(r=r,k=k,b=b,case=case,**opt))
    # Native-width failure of the common capped amplifier even on the periodic control.
    rows.append(trial(r=128,k=128,b=1,case='signed',flips=2,over=4))
    save(rows)
    print(json.dumps(json.loads(OUT.read_text())['seed_panel']))
