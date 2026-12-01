"""Two RF-offset row combs on one balanced diode pair, with a four-copy data packet."""
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("packet", HERE.parent / "round-0008/probe.py")
packet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packet)
N, T, BRIGHT, WPH, SEED = 16, 40., 60000., 60000., 171126
P = N // 2
HF = 6.62607015e-34 * 299792458 / 1540e-9 * 1e15  # fJ
QE, TX, FLAT, WP, SSB, COMBINE = .85, .72, .20, .8, .50, .50
DX, DELAY, HEAD = .70, .85, 4.
TAU = 1000/(2*np.pi*15)  # ps, one-pole detector/TIA at 15 GHz
PAIR = (12112773, 12112774)
norm = np.linalg.norm

SETTINGS = dict(seed=SEED,R=N,K=N,pitch_GHz=25,packet_ps=T,vector_period_ps=1000,
    photons_per_unit=BRIGHT,detected_weight_photons_per_unit_row_norm=WPH,
    photon_fJ=HF,source_eff=FLAT,writer_peak_transmission=TX,weight_path=WP,
    detector_QE=QE,frequency_shifter_transmission=SSB,row_pair_combiner_transmission=COMBINE,
    data_fanout_excess=DX,extension_excess=DELAY,IQ_writer_component_range=HEAD,
    receiver_pole_GHz=15,thermal_electrons_rms_per_demodulated_quadrature=80,
    gate="For both matrices and every column require full optical packet relative RMS <=0.10 and absolute projected field gain within 1 dB of unity; no sample-based scalar fit.",
    evidence="Conditional time-domain optical interference, sampled Poisson photodetection, causal linear electrical pole and native IQ rewrite. No fabricated receiver, shifter, driver or delay tree.",
    parent="Round 16 delayed packet collection and models/comb_overlap.py balanced signed row readout. Round 16 32 taps: zero of eight signed B=3 trials passed, median cascade RMS 0.08739 but gain requests up to 20.61 dB. Archived notes/scattering_multipliers.md distinguishes product counts from retained outputs.",
    compiler="Set signed native weight MZMs by 10-bit quantized arcsine(Wij / maxabs(W)) using one gain/launch scale per layer. Two common pre-shifted carriers (+3.125,+9.375 GHz relative to native) feed even and odd rows. Pair them by passive 3 dB couplers. Reconstruct both complex rows from the two complex RF correlations of one real difference current. Optical amplitudes/fixed read gains determined before X arrives.",
    omissions="Excluded external memory transport beyond stated word charge, actual inverse-sine compiler, DAC/driver losses above proxy, RF fanout and real comb shaping beyond efficiency, photodiode/TIA nonlinearity except explicit peak stress, laser RIN, oscillator drift beyond assigned phases, thermal control beyond shared rail and standby outside active 1 GHz. Flat burst sources, dispersion-free switching and phase-registered delays are conditional. No shared-W credit.")
def hardware():
    k=8*np.arange(N)
    lo=np.r_[k+1,k+3]
    images=np.r_[k-1,k-3]
    hetero=np.subtract.outer(k,lo).ravel()
    centers=np.unique(np.r_[k,lo,images])
    all_rf=np.unique(np.subtract.outer(centers,centers))
    return dict(native_teeth=N,native_span_THz=.375,master_comb_teeth=N,
        shifted_LO_teeth_per_receiver_pair=2*N,active_shifted_teeth_across_all_pairs=2*N,
        distinct_intended_optical_centers_including_native=len(np.union1d(k,lo)),
        distinct_centers_including_residual_images=len(centers),finest_address_pitch_GHz=3.125,
        shifted_LO_enclosing_grid_bins=int(np.ptp(lo)+1),enclosing_grid_bins_with_images=int(np.ptp(centers)+1),
        intended_centers_span_THz=float((max(lo)-min(k))*.003125),
        total_span_including_images_THz=float(np.ptp(centers)*.003125),
        admitted_caps_for_16_tooth_master_or_32_active_LO=[64,128,256,516],
        admitted_caps_for_contiguous_fine_grid_or_80_centers_with_images=[128,256,516],
        source_span_limit_THz=6.5,nonlinear_idler_teeth=0,
        signed_RF_data_LO_centers=len(np.unique(np.r_[hetero,-hetero])),
        absolute_RF_data_LO_centers=len(np.unique(abs(hetero))),
        raw_diode_RF_centers_including_self_beats_and_images=len(all_rf),
        max_raw_diode_RF_GHz=float(np.max(all_rf)*3.125),
        data_LO_optical_pair_terms_per_receiver_pair_per_period=N*2*N,
        useful_diagonal_terms_per_receiver_pair=2*N,nonlinear_guide_visits=0,
        number_of_four_copy_or_eight_copy_receivers=P,installed_photodiodes=2*P,
        balanced_optical_hybrids=P,real_RF_mixer_integrators=4*P,
        standby_per_layer="Two global offset generators and filtered SSB modulators, 16 row feeds in two fanouts, 256 signed MZM weight cells and 256 DACs, 8 lossy pair combiners, 8 balanced receivers, 32 RF integrators, 16 nested IQ output MZMs and a phase-registered carrier demux/remux. One input 1:8 row-pair fanout. Upstream 1:M tap splitter with M-1 couplers and M-1 timed binary switches plus M optical delay paths up to (M-1)*40 ps. Per two-stage pipeline install two banks. No optical amplifier or nonlinear mixing guide.",
        schedule="One 40 ps input packet per column. Split its energy M ways, delay each entire packet and actively serialize to a single rail before the 1:8 fanout. Relative optical phases trimmed. Weight light spans all M periods, priced by total photons; average LO power halves from M=4 to 8. One cold frame per column incl. 8-pole-time-constant tail, then 6 ps writer guard and 40 ps output; M=8 totals 450.9 ps plus electronic latency within a 1 ns frame. Tested waveform uses fresh state and dark guard between frames. Continuous RF lock and clock assumed; 1 GHz is conditional on programming/settling throughput.",
        full_system_GMAC_s_per_layer=256,useful_GMAC_s_per_installed_balanced_pair=32,
        useful_MAC_per_eight_copy_40ps_receiver_pair_visit=4,
        useful_MAC_per_nonlinear_guide_visit=None,
        throughput_note="No nonlinear guide denominator. Counting each of the 256 independently programmed weight MZM guides as one cell gives 1 GMAC/s per weight cell at 1 Gvector/s; counting all optical components changes this denominator. B columns take B ns at steady state.",
        raw_products_note="Each illuminated row pair has 512 ordered data/LO terms per period; 32 matching-tooth products contribute to the two complex row outputs. Count only R*K*B real MACs for the workload, even for IQ stress. Copies, conjugate beats, shot noise, self-beats and residual images add zero useful MACs. Quoted spectral spans are carrier-center demands; gated pulses also have continuous skirts.")
SETTINGS.update(hardware=hardware(),receiver="Both difference-count Poisson streams contain the full optical self and cross terms. Integrate the causal 15 GHz pole against complex RF sinusoids and apply its known scalar inverse at the two IFs. At eight periods all even one-eighth-grid beats from common-mode signal/LO intensities integrate to zero at the two odd IFs. At four periods window-edge leakage survives diode imbalance. Timing and carrier synchronization are ideal apart from stated per-copy phase. The endpoint gate includes electrical ringdown in darkness.",
    gain="Absolute regenerated native scale of 60000 photons per squared coefficient. A fixed analog normalization by sqrt(detected data unit * detected LO row unit) sets the drive; no post hoc fitting. This is destructive O/E/O, with the replacement optical carrier fully priced and no optical gain stage. Prior optical amplifier gain requests are therefore reported only for those controls. Input launch is separate and charged once for an isolated two-layer run. Full time samples, including first-stage writer transients, off-native content and receiver fluctuations, feed the next independent matrix.",
    energy="All reported subsystem energy per R*K*B is a design ledger in fJ. 1 fJ incoming digital word, 20 fJ per signed weight update, two 10 mW SSB RF drives during illumination, 10 fJ per switch depth and bin, 190 fJ per balanced front end and separately per real mixer/integrator, 70 fJ per output drive, 8 mW combined clock/bias per layer. Four-way nested IQ MZM needs a flat carrier at 4 H^2 photons per output unit. Price two CW-detuned weight branches before their 3 dB merger. External input carrier and two IQ drivers reported separately at matching headroom. Short optical bursts and lossless idle gating conditional; no discounts for repeated W. Direct 90-degree homodyne row control uses 32 balanced pairs, 32 charge integrators, no shifted LO or replica loss. Its two reference phases are ideal.",
    uncertainty="16 independent W,V pairs share seed panels across B and policy. One charge-noise realization per column; fractions and Wilson intervals describe this Monte Carlo panel only. Delays, image leakage, detector mismatch, clipping and source/receiver costs are assumptions, not empirical distributions. A diode mismatch delta multiplies expected electron counts by 1+delta and 1-delta.")
def save(rows,finding,**extra):
    (HERE/'measurements.json').write_text(json.dumps(dict(settings=SETTINGS,seed=SEED,
        finding=finding,rows=rows,**extra),allow_nan=False,indent=1)+'\n')

@lru_cache(None)
def grid(m,copies,offsets,tail):
    t=(np.arange(m*copies)+.5)/m
    native=np.exp(2j*np.pi*np.arange(N)[:,None]*t[:m])
    shifts=np.exp(2j*np.pi*np.asarray(offsets)[:,None]*t)
    omega=np.asarray(offsets)*2*np.pi/T
    left=(copies-t)*T+tail
    # Integrated response of an electron impulse at time t to the demodulator.
    # The inverse of the infinite-gate single-pole transfer is fixed in the mixer.
    receive=shifts*(1-np.exp(-(1/TAU-1j*omega[:,None])*left))
    return native,shifts,receive

def stage(weight,field,target,rng,copies,offsets,tail,m,ideal,drift,image_db,limit_mA,direct,imbalance):
    basis,phase,read=grid(m,copies,offsets,tail)
    b=len(field)
    peak=np.max(abs(weight))
    angle=np.arcsin(weight/peak)
    qangle=np.rint(angle*1022/np.pi)*np.pi/1022
    program=weight if ideal else peak*np.sin(qangle)
    if direct:
        # Four output ports on each *separate* spatial row, identical light and noise conventions.
        data_ph=BRIGHT*DX*QE/N
        sig=field[:,None,:]*np.sqrt(data_ph)
        lo=(program@basis)*np.sqrt(WPH)
        plus=np.stack([abs(sig+lo)**2,abs(sig+1j*lo)**2],axis=-2)/(4*m)
        minus=np.stack([abs(sig-lo)**2,abs(sig-1j*lo)**2],axis=-2)/(4*m)
        phases=np.zeros((b,1))
    else:
        wd=np.tile(program@basis,(1,copies)).reshape(P,2,-1)
        image=0 if ideal else 10**(-image_db/20)
        lo=np.sum(wd*(phase+image*phase.conj()),axis=1)*np.sqrt(WPH/copies)
        data_ph=BRIGHT*DX*DELAY*QE/P
        phases=rng.normal(0,drift,(b,copies)) if not ideal else np.zeros((b,copies))
        signal=(field[:,None,:]*np.exp(1j*phases)[:,:,None]).reshape(b,-1)*np.sqrt(data_ph/copies)
        plus=abs(signal[:,None,:]+lo)**2/(2*m)
        minus=abs(signal[:,None,:]-lo)**2/(2*m)
    # Residual relative responsivity difference; the actual two shot streams are independent.
    plus*=1+imbalance
    minus*=1-imbalance
    ma_per_count=1.602176634e-19*1e15*m/T
    peak_mA=float(max(plus.max(),minus.max())*ma_per_count)
    limit=limit_mA/ma_per_count
    clip=float((np.sum(np.maximum(plus-limit,0))+np.sum(np.maximum(minus-limit,0)))/(plus.sum()+minus.sum()))
    plus=np.minimum(plus,limit); minus=np.minimum(minus,limit)
    counts=plus-minus if ideal else rng.poisson(plus)-rng.poisson(minus)
    if direct:
        dc=1-np.exp(-((1-(np.arange(m)+.5)/m)*T+tail)/TAU)
        charges=counts@dc
        if not ideal:
            charges+=rng.normal(0,80,charges.shape)
        est=(charges[:,:,0]+1j*charges[:,:,1])/np.sqrt(data_ph*WPH)
    else:
        est=counts@read.T
        if not ideal:
            thermal=rng.normal(size=est.shape)+1j*rng.normal(size=est.shape)
            est+=80*thermal*np.sqrt(1+(np.asarray(offsets)*2*np.pi*TAU/T)**2)
        est=est.reshape(b,N)/np.sqrt(data_ph*WPH)
    # Dual-parallel IQ MZM: carrier amplitude 2H at chip, read field H(sin I+i sin Q).
    # Near the leading edge, the held phase drive is still settling in the dark guard.
    settle=1 if ideal else 1-np.exp(-(6+(np.arange(m)+.5)*T/m)/3.)
    def drive(x):
        a=np.arcsin(np.clip(x/HEAD,-1,1))
        if not ideal:
            a=np.rint(a*1022/np.pi)*np.pi/1022
        return HEAD*np.sin(a[:,:,None]*settle)
    out=np.sum((drive(est.real)+1j*drive(est.imag))*basis[None,:,:],axis=1)
    truth=target@basis
    denom=norm(truth,axis=1)
    proj=np.sum(truth.conj()*out,axis=1)/denom**2
    coeff=out@basis.conj().T/m
    error=coeff-target
    # Rail energies are fJ per layer over B fresh frames, including all cold light.
    rails=dict(fresh_W_words=b*N*N*1.,weight_DAC_and_driver=b*N*N*20.,
        flat_weight_light=b*WPH*N*N*peak**2*HF/(FLAT*TX*WP*QE*SSB*COMBINE),
        output_IQ_carrier=b*N*4*HEAD**2*BRIGHT*HF/(FLAT*TX),
        output_IQ_drivers=b*2*N*70.,balanced_frontend=b*P*190.,
        RF_mix_integrate_hold=b*4*P*190.,data_delay_switch=b*copies*10*np.ceil(np.log2(copies)),
        two_SSB_RF_drives=b*2*10.*copies*T,clock_bias_reference=b*8000.)
    if direct:
        rails.update(flat_weight_light=rails['flat_weight_light']*SSB*COMBINE,
            balanced_frontend=b*2*N*190.,RF_mix_integrate_hold=b*2*N*190.,
            data_delay_switch=0.,two_SSB_RF_drives=0.)
    return out,dict(max_delivered_optical_pJ=float(np.max(np.mean(abs(out)**2,axis=1))*BRIGHT*HF/1000),
        rms=float(norm(out-truth)/norm(truth)),column_rms=(norm(out-truth,axis=1)/denom).tolist(),
        projected_gain_dB=(20*np.log10(abs(proj))).tolist(),projected_phase_rad=np.angle(proj).tolist(),
        full_field_power_gain_dB=(20*np.log10(norm(out,axis=1)/denom)).tolist(),
        I_abs_rms=float(np.mean(error.real**2)**.5),Q_abs_rms=float(np.mean(error.imag**2)**.5),
        first_output_abs_error=abs(error[:,0]).tolist(),target_first_output_abs=abs(target[:,0]).tolist(),
        nonnative_fraction_of_target=float(norm(out-coeff@basis)**2/norm(truth)**2),
        peak_diode_mA=peak_mA,diode_overload_fraction=clip,writer_clipped_components=int(np.count_nonzero(abs(est.real)>HEAD)+np.count_nonzero(abs(est.imag)>HEAD)),
        max_abs_weight=float(peak),weight_quantization_rel_fro=float(norm(program-weight)/norm(weight)),
        wall_fJ=rails,fresh_fJ_MAC=sum(rails.values())/(N*N*b),measured_peak_copy_phase_rad=float(np.max(abs(phases))))

def trial(seed,b,case,mode='tail',m=128,ideal=False,drift=.01,image_db=40.,limit=5.,imbalance=0.):
    direct=mode=='direct IQ'
    copies=1 if direct or mode=='one' else (8 if mode=='eight' else 4)
    offsets=(1/8,-1/8) if mode=='mirror' else (1/8,3/8)
    if direct:
        offsets=(0.,0.)
    tail=0. if mode=='edge' else 8*TAU
    basis=grid(m,copies,offsets,tail)[0]
    w,v,x=packet.operands(N,b,seed,case)
    target=x
    field=x@basis
    stages=[]
    for depth,mat in enumerate((w,v)):
        target=target@mat.T
        rng=np.random.default_rng([SEED,seed,b,depth])
        field,row=stage(mat,field,target,rng,copies,offsets,tail,m,ideal,drift,image_db,limit,direct,imbalance)
        stages.append(row)
    return dict(role='matched IQ control' if direct else 'candidate',diode_half_mismatch=imbalance,seed=seed,B=b,case=case,mode=mode,samples_per_period=m,
        ideal_electronics=ideal,copy_phase_sd_rad=drift,image_suppression_dB=image_db,
        diode_limit_mA=limit,receiver_tail_ps=tail,offsets_GHz=[25*f for f in offsets],
        copies=copies,guide_visits_nonlinear=0,receiver_pair_packets=b*(2*N if direct else P),
        receiver_pair_40ps_windows=b*(2*N if direct else P)*copies,useful_MAC_per_layer=N*N*b,real_weight_words_charged=N*N*b,
        distinct_W_words_per_layer=N*N,output_native_complex_values=N*b,
        fresh_fJ_MAC=float(np.mean([s['fresh_fJ_MAC'] for s in stages])),
        external_input_allocated_carrier_and_drive_fJ_per_MAC=(4*HEAD**2*BRIGHT*HF/(FLAT*TX)+140)/N,
        stages=stages,passed=bool(all(max(s['column_rms'])<=.10 and max(abs(np.array(s['projected_gain_dB'])))<=1 for s in stages)))

def run():
    pilot=[trial(SEED,3,'IQ',mode) for mode in ('one','mirror','edge','tail')]
    save(pilot,'Pilot compares one period, colliding image, early electrical gate and four copies with receiver ringdown.')
    rows=pilot+[r for r in json.loads((HERE.parent/'round-0016/measurements.json').read_text())['rows']
                if r.get('role')=='archived paired comparison']
    for seed in PAIR:
        for b in [1,3]:
            rows.append(trial(seed,b,'signed'))
            rows.append(trial(seed,b,'signed','eight',imbalance=.02))
    for seed in range(SEED+1,SEED+17):
        for b in (1,3):
            for case in ('signed','IQ','null'):
                rows.append(trial(seed,b,case))
        for mode in ('one','mirror','edge'):
            rows.append(trial(seed,3,'IQ',mode))
    for mode in ('one','mirror','edge','tail'):
        rows.append(trial(SEED,3,'IQ',mode,m=512,ideal=True,limit=1000.))
    for drift,image_db,limit in [(.15,40,5),(.01,20,5),(.01,40,.15)]:
        for seed in range(SEED+1,SEED+9):
            rows.append(trial(seed,3,'IQ',drift=drift,image_db=image_db,limit=limit))
    for seed in range(SEED+1,SEED+17):
        for mode in ('tail','eight','direct IQ'):
            if mode=='direct IQ':
                rows.append(trial(seed,3,'IQ',mode))
            for skew in (.02,.06):
                rows.append(trial(seed,3,'IQ',mode,imbalance=skew))
    for seed in PAIR:
        for b in (1,3):
            rows.append(trial(seed,b,'signed','direct IQ'))
    for seed in range(SEED+1,SEED+9):
        rows.append(trial(seed,3,'crest'))
    for seed in range(SEED+1,SEED+17):
        for b in (1,3):
            for case in ('signed','IQ','null'):
                if b!=3 or case!='IQ':
                    rows.append(trial(seed,b,case,'eight',imbalance=.02))
        rows.append(trial(seed,3,'IQ','eight'))
    # Fixed all-basis full complex small-signal check, with the physical finite tail.
    checks=[]
    for m in (128,512):
        basis=grid(m,8,(1/8,3/8),8*TAU)[0]
        w,_,_=packet.operands(N,1,SEED,'IQ')
        x=np.r_[np.eye(N),1j*np.eye(N)]
        for tau in (8.,24.):
            _,st=stage(w,x@basis,x@w.T,np.random.default_rng(SEED),8,(1/8,3/8),tau*TAU,m,
                       True,0.,100.,1000.,False,.02)
            checks.append(dict(samples=m,tail_tau=tau,full_basis_complex_rms=st['rms']))
            assert st['rms'] < (0.0002 if tau==8. else 1e-10)
    summary=[]
    for b,case,mode in [(b,c,'tail') for b in (1,3) for c in ('signed','IQ','null')]+[(b,c,'eight') for b in (1,3) for c in ('signed','IQ','null')]+[(3,'IQ',mode) for mode in ('one','mirror','edge')]:
        group=[r for r in rows if r.get('role')=='candidate' and SEED<r['seed']<=SEED+16 and
               (r['B'],r['case'],r['mode'],r['copy_phase_sd_rad'],r['image_suppression_dB'],r['diode_limit_mA'],r['diode_half_mismatch'])==(b,case,mode,.01,40.,5.,.02 if mode=='eight' else 0.)]
        k=sum(r['passed'] for r in group); n=len(group); p=k/n; z=1.96
        rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))
        wilson=(p+z*z/(2*n)+np.array([-rad,rad]))/(1+z*z/n)
        summary.append(dict(B=b,case=case,mode=mode,pairs=n,passed=k,wilson95=np.clip(wilson,0,1).tolist(),
            cascade_rms_q10_q50_q90=np.quantile([r['stages'][1]['rms'] for r in group],[.1,.5,.9]).tolist(),
            restored_gain_dB_minmax=[fn(g for r in group for s in r['stages'] for g in s['projected_gain_dB']) for fn in (min,max)],
            fresh_fJ_MAC_median=float(np.median([r['fresh_fJ_MAC'] for r in group]))))
    stress=[]
    for mode in ('tail','eight','direct IQ'):
        for skew in (0.,.02,.06):
            group=[r for r in rows if r.get('mode')==mode and r['case']=='IQ' and r['B']==3 and
                SEED<r['seed']<=SEED+16 and r['diode_half_mismatch']==skew and r['copy_phase_sd_rad']==.01 and
                r['image_suppression_dB']==40 and r['diode_limit_mA']==5]
            if group:
                stress.append(dict(mode=mode,diode_half_mismatch=skew,n=len(group),passed=sum(r['passed'] for r in group),
                    median_pair_rms=float(np.median([r['stages'][1]['rms'] for r in group])),
                    median_fresh_fJ_MAC=float(np.median([r['fresh_fJ_MAC'] for r in group]))))
    save(rows,'At +/-2% responsivity imbalance the four-copy two-row receiver passed 0/16 complex B=3 trials. Eight copies rejected the self-beats and passed 16/16, at higher energy than a perfectly balanced conventional IQ receiver.',summary=summary,mismatch_and_direct_control=stress,all_basis_checks=checks)

if __name__=='__main__':
    run()
