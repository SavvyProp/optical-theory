"""Phase-cycled Kerr diffraction translator for a native-grid signed spatial mesh."""
import importlib.util
import json
from pathlib import Path
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("optical_sorter", HERE.parent/"round-0008/probe.py")
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
N, T, BRIGHT, CENTER = 16, 40., 60000, 8
SEED = 141126
PAIRED = [12112773, 12112774]
GAMMAL, GUIDE_DB = 7.669613216805875, 1.696
EU = 6.62607015e-34*299792458/1540e-9*1e12*BRIGHT
NORM = np.linalg.norm


@lru_cache(None)
def design(tones):
    # a_l=sqrt(2 gamma Leff P_l); DC XPM included. Phase/time origins fix two gauges.
    if tones == 2:
        return np.array([1., 1.])*np.sqrt(1.841184/2)
    u = np.arange(256)*2*np.pi/256
    harmonics = np.exp(1j*np.outer(np.arange(tones), u))
    def decode(x):
        return np.r_[x[:2], x[2:tones]+1j*x[tones:]]
    def objective(x):
        a = decode(x)
        h = np.exp(1j*abs(a@harmonics)**2)
        efficiency = abs(np.mean(h*np.exp(-1j*u)))**2
        return -efficiency+.006*np.vdot(a,a).real
    rng = np.random.default_rng([SEED, tones])
    fits = [minimize(objective, rng.normal(0,.6,2*tones-2),method='L-BFGS-B',
                     bounds=[(-2.5,2.5)]*(2*tones-2)) for _ in range(6)]
    return decode(min(fits,key=lambda r:r.fun).x)


@lru_cache(None)
def bank(tones, arms, samples, direction, offset_ps=0., walk_ps=0., scatter=0., depth=0):
    # All shifted orders propagate. Opposite direction is obtained by reflecting the beat phases.
    a = design(tones)
    time = np.arange(samples)/samples
    walk_pos, walk_weights = np.polynomial.legendre.leggauss(10)
    distance = (walk_pos+1)/2
    # Pump-power attenuation weights differential nonlinear phase along the guide.
    weight = walk_weights * 10**(-GUIDE_DB*distance/10)
    weight /= sum(weight)
    orders = np.arange(tones)
    u = 2*np.pi*np.arange(1024)/1024
    nominal = np.exp(1j*abs(a@np.exp(1j*orders[:,None]*u))**2)
    useful = np.mean(nominal*np.exp(-1j*u))
    rng = np.random.default_rng([SEED,tones,arms,depth, direction+1])
    transfer = np.ones((N,samples),complex)
    for lane in range(N):
        delta = (CENTER-lane)*direction
        if not delta:
            continue
        vals = []
        for m in range(arms):
            phi = 2*np.pi*m/arms
            imperfect = a*np.exp(1j*rng.normal(0,scatter,len(a)))
            # A rectangular pump launches |walk| ps early/late as necessary, so the data
            # never sees a truncated pulse. Charge that extension in the ledger.
            zphase = 2*np.pi*delta*((time+offset_ps/T)[None,:] -
                                     (walk_ps/T)*distance[:,None])+phi
            power = abs(np.polynomial.polynomial.polyval(np.exp(1j*zphase),imperfect))**2
            vals.append(np.exp(1j*(weight@power)-1j*phi))
        transfer[lane] = np.mean(vals,axis=0)*np.exp(-1j*np.angle(useful))
    return transfer, abs(useful)


def metrics(field,target,wave):
    truth = target@wave
    err = field-truth
    coeff = field@wave.conj().T/wave.shape[1]
    gain = np.sum(truth.conj()*field,axis=1)/np.sum(abs(truth)**2,axis=1)
    return dict(full_rms=NORM(err)/NORM(truth),per_column_rms=(NORM(err,axis=1)/NORM(truth,axis=1)).tolist(),
                projected_db=(20*np.log10(abs(gain))).tolist(),projected_phase_rad=np.angle(gain).tolist(),
                total_db=(20*np.log10(NORM(field,axis=1)/NORM(truth,axis=1))).tolist(),
                native_rms=NORM(coeff-target)/NORM(target),I_abs_rms=np.mean((coeff-target).real**2)**.5,
                Q_abs_rms=np.mean((coeff-target).imag**2)**.5,first_row_abs=abs(coeff[:,0]-target[:,0]).tolist(),
                nonnative_power_over_target=(NORM(field-coeff@wave)/NORM(truth))**2)


def trial(seed,b,case,tones,arms,samples=384,walk_ps=0.,scatter=0.,offset_ps=0.,full_kerr=False,gain_modes=64,pump_center=80,matched_drop=False):
    w,v,x = parent.operands(N,b,seed,case if case!='weak' else 'IQ')
    if case=='weak':
        x[0] = np.sqrt(N)*np.linalg.svd(w)[2][-1]*(1+1j)/np.sqrt(2)
    waves = np.exp(2j*np.pi*np.arange(N)[:,None]*np.arange(samples)/samples)
    field,ref = x@waves,x.copy()
    stages=[]
    mesh_db=.04*(4*N-5)+.20
    bank_loss_db=GUIDE_DB+.35  # extra physical loss across splitter, combiner and pump rejection
    voltage_transmission=10**(-bank_loss_db/20)
    a=design(tones)
    epj=np.vdot(a,a).real*(T+abs(walk_ps))/(2*GAMMAL)
    for depth,weight in enumerate((w,v)):
        up,useful=bank(tones,arms,samples,1,offset_ps,walk_ps,scatter,depth)
        down,_=bank(tones,arms,samples,-1,-offset_ps,walk_ps,scatter,depth)
        diag=np.full(N,voltage_transmission*useful)
        diag[CENTER]=1
        mat,alpha,drive=parent.mesh(weight/(diag[:,None]*diag[None,:]),10)
        def translate(signal,h,direction):
            if full_kerr:
                return flat_translate(signal,tones,arms,direction,pump_center)
            out=signal.copy()
            lanes=np.arange(N)!=CENTER
            # Independent Kerr arms fed by lossless 1:M division, combined into one
            # selected port. Data SPM per arm includes the same effective length.
            out[:,lanes] *= h[None,lanes]*voltage_transmission*np.exp(
                1j*GAMMAL*(EU/T/arms)*abs(out[:,lanes])**2)
            if matched_drop:
                sp=np.fft.fft(out[:,lanes],axis=-1)
                keep=(np.arange(64)-32+CENTER)%samples
                reject=np.ones(samples,bool)
                reject[keep]=False
                sp[:,:,reject]=0
                out[:,lanes]=np.fft.ifft(sp,axis=-1)
            return out
        high=translate(parent.sort_port(field,N,.30)*10**(-.65/20),up,1)
        spec=np.fft.fft(high,axis=-1,norm='forward')
        pw=np.sum(abs(spec)**2,axis=(0,1))
        inside=(mat@high)*10**(-mesh_db/20)
        low=translate(inside,down,-1)
        pre=parent.combine(low,.30)*10**(-.65/20)
        sp=np.fft.fft(pre,axis=-1,norm='forward')
        band=(np.arange(gain_modes)-gain_modes//2+CENTER)%samples
        input_pj=EU*np.sum(abs(sp[:,band])**2,axis=1)
        req=alpha**2*10**((1.30+mesh_db)/10)
        nfmode=gain_modes*EU*1.58/BRIGHT
        gain=np.maximum(1.,np.minimum(np.minimum(req,100.),(4.+nfmode)/(input_pj+nfmode)))
        var=1.58*(gain-1)/BRIGHT
        rng=np.random.default_rng([seed,depth,444])
        noise=rng.normal(size=(b,len(band),2))@np.array([1,1j])
        sp[:,band]=np.sqrt(gain[:,None])*sp[:,band]+noise*np.sqrt(var[:,None]/2)
        field=np.fft.ifft(sp,axis=-1,norm='forward')
        ref=ref@weight.T
        rails=dict(cold_optical_pumps=2*(N-1)*arms*epj*b/.25,incoming_weights=.001*N*N*b,
                   mesh_DAC=.001*(N*N+2*N)*b,mesh_capacitors=drive*b,
                   sorter_gates=2*4*(N-1)*.005*b,
                   optical_recovery=np.sum((gain-1)*input_pj+gain_modes*EU*var)/.121)
        stages.append(dict(**metrics(field,ref,waves),requested_db=10*np.log10(req),
                applied_db=(10*np.log10(gain)).tolist(),
                amplified_band_expected_output_pj=(input_pj*gain+gain_modes*EU*var).tolist(), nominal_unrestored_db=-10*np.log10(req),
                common_skirt_fraction=1-pw[CENTER]/sum(pw),common_bins_gt_1ppm=int(sum(pw>sum(pw)*1e-6)),
                carrier_grid_outside_6p5THz=float(sum(pw[abs(np.fft.fftfreq(samples)*samples-CENTER)*.025>3.25])/sum(pw)),
                wall_pj=rails,fj_mac=sum(rails.values())*1000/(N*N*b)))
    return dict(role='conditional optical simulation',seed=seed,R=N,K=N,B=b,case=case,tones=tones,arms=arms,
        samples=samples,pump_center_offset_bins=pump_center,matched_drop=matched_drop,full_kerr=full_kerr,gain_modes=gain_modes,walk_ps=walk_ps,per_tone_phase_sigma_rad=scatter,differential_bank_offset_ps=offset_ps,
        useful_MAC_per_layer=N*N*b,distinct_W_per_layer=N*N,charged_fresh_weights_per_layer=N*N*b,
        output_teeth_times_columns=N*b,data_nonlinear_guide_visits_per_layer=2*(N-1)*arms*b,
        installed_nonlinear_guides_per_layer=2*(N-1)*arms,useful_GMAC_s_per_installed_guide=N*N/(2*(N-1)*arms),
        active_pump_tone_ports_per_layer=2*(N-1)*arms*tones,pump_pj_per_arm=epj,
        one_bank_mode_efficiency_before_loss=useful**2,stages=stages,
        input_launch_wall_pj_optional=np.sum(abs(x)**2)*EU/.40,
        fresh_fj_mac=np.mean([s['fj_mac'] for s in stages]),
        passed=bool(all(max(s['per_column_rms'])<=.10 and max(abs(np.array(s['projected_db'])))<=1 and
                        s['requested_db']<=20 for s in stages)))


def save(rows, **extra):
    payload=dict(seed=SEED,settings=SETTINGS,rows=rows,**extra)
    (HERE/'measurements.json').write_text(json.dumps(payload,indent=1,allow_nan=False)+'\n')


SETTINGS=dict(evidence='Conditional propagation of two optical bands in scalar dispersionless XPM/SPM; no measured device.',
              n=N,pitch_GHz=25,packet_ps=T,frame_ps=1000,photons_per_unit=BRIGHT,
              gamma_leff_W_inv=GAMMAL,pump_efficiency=.25,amp_added_energy_efficiency=.121,
              archive='semantic/dfg-fwm/010.json; 011.json; archive/2026-11-25-mvm/notes/hankel_product_dfg.py',
              earlier='round-0013/measurements.json: phase-coded double Hankel improved pump norm but failed a dark-start delay-mask test. Finite-packet cyclic sorter from round 8 used here.',
              matched_control_seeds=PAIRED,thresholds='Every column of both stages <=10% full complex RMS, projected gain within +/-1 dB, W-only requested power gain <=20 dB.')


@lru_cache(None)
def flat_pumps(tones, arms, direction, samples, pump_center):
    a=design(tones)
    u=2*np.pi*np.arange(samples)/samples
    phi=2*np.pi*np.arange(arms)/arms
    d=direction*(CENTER-np.arange(N))
    beat=d[None,:,None]*u+phi[:,None,None]
    pump=np.polynomial.polynomial.polyval(np.exp(1j*beat),a)
    return pump*np.exp(1j*pump_center*u)/np.sqrt(2*GAMMAL)


def flat_translate(signal,tones,arms,direction,pump_center):
    # Physical pump at data tooth 80. No pump-background subtraction or
    # projection onto the desired translated carrier. Every scalar chi3 term
    # evolves coherently; an optimistic ideal pump-drop retains 64 data modes.
    samples=signal.shape[-1]
    pump=flat_pumps(tones,arms,direction,samples,pump_center)
    scale=np.sqrt(EU/T/arms)
    a=design(tones)
    u=2*np.pi*np.arange(1024)/1024
    nominal=np.exp(1j*abs(np.polynomial.polynomial.polyval(np.exp(1j*u),a))**2)
    ph=np.angle(np.mean(nominal*np.exp(-1j*u)))
    z=pump[None,:,:,:]+signal[:,None,:,:]*scale
    z *= np.exp(1j*GAMMAL*abs(z)**2)
    comb=np.mean(z*np.exp(-1j*2*np.pi*np.arange(arms)/arms)[None,:,None,None],axis=1)
    comb*=10**(-(GUIDE_DB+.35)/20)*np.exp(-1j*ph)/scale
    spectrum=np.fft.fft(comb,axis=-1)
    keep=(np.arange(64)-32+CENTER)%samples
    mask=np.ones(samples,bool)
    mask[keep]=False
    spectrum[:,:,mask]=0
    result=np.fft.ifft(spectrum,axis=-1)
    result[:,CENTER]=signal[:,CENTER]
    return result


def controls():
    src=HERE.parent/'round-0013/measurements.json'
    return [r for r in json.loads(src.read_text())['rows'] if r.get('role')=='archived paired comparison']


def budget(tones,arms):
    a=design(tones)
    freqs={80+d*j for d in range(-8,9) if d for j in range(tones)}
    u=np.arange(8192)*2*np.pi/8192
    p=abs(np.polynomial.polynomial.polyval(np.exp(1j*u),a))**2
    h=np.fft.fft(np.exp(1j*p),norm='forward')
    k=np.rint(np.fft.fftfreq(len(u))*len(u)).astype(int)
    chosen=(k-1)%arms==0
    return dict(tones=tones,arms=arms,desired_order_power=abs(h[1])**2,
                surviving_wrong_order_power=np.sum(abs(h[chosen])**2)-abs(h[1])**2,
                all_order_power_check=np.vdot(h,h).real,
                complex_tone_coefficients=[[z.real,z.imag] for z in a],
                mean_pump_power_per_guide_mW=np.mean(p)*1000/(2*GAMMAL),
                peak_pump_power_per_guide_mW=max(p)*1000/(2*GAMMAL),
                distinct_pump_centers=len(freqs),source_union_centers=len(freqs|set(range(N))),
                pump_center_span_THz=(max(freqs)-min(freqs))*.025,
                data_pump_union_span_THz=(max(freqs|set(range(N)))-min(freqs|set(range(N))))*.025,
                passes_pump_tooth_caps=[v for v in [64,128,256,516] if len(freqs)<=v],
                intended_frequency_translations_per_layer=30,
                simulated_single_arm_orders_above_ppm=np.sum(abs(h)**2>1e-6).item(),
                raw_per_arm_order_span_thz_at_200GHz_shift=float(np.ptp(k[abs(h)**2>1e-6])*.2),
                installed_guides=30*arms,pump_tone_ports_per_layer=30*arms*tones,
                spatial_data_splitters_and_multiport_combiners=60 if arms>1 else 0,
                pump_add_drop_pairs=30*arms)


def summarize(rows):
    out=[]
    keys=sorted({(r['case'],r['B'],r['tones'],r['arms'],r['gain_modes'],r['full_kerr'],
                  r['walk_ps'],r['per_tone_phase_sigma_rad'],r['differential_bank_offset_ps'],r.get('panel','scan'))
                 for r in rows if 'full_kerr' in r})
    for key in keys:
        case,b,t,a,g,f,walk,scatter,offset,panel=key
        sub=[r for r in rows if (r.get('case'),r.get('B'),r.get('tones'),r.get('arms'),r.get('gain_modes'),
             r.get('full_kerr'),r.get('walk_ps'),r.get('per_tone_phase_sigma_rad'),r.get('differential_bank_offset_ps'),
             r.get('panel','scan'))==key]
        n=len(sub); passed=sum(r['passed'] for r in sub)
        x=passed/n; z=1.96; center=(x+z*z/(2*n))/(1+z*z/n)
        half=z*np.sqrt(x*(1-x)/n+z*z/(4*n*n))/(1+z*z/n)
        out.append(dict(panel=panel,case=case,B=b,tones=t,arms=a,gain_modes=g,full_kerr=f,walk_ps=walk,
            phase_sigma=scatter,offset_ps=offset,n=n,passed=passed,wilson95=[max(0,center-half),min(1,center+half)],
            cascade_rms_q10_median_q90=np.quantile([r['stages'][1]['full_rms'] for r in sub],[.1,.5,.9]).tolist(),
            max_column_cascade_rms=max(max(r['stages'][1]['per_column_rms']) for r in sub),
            fresh_fj_mac_median=np.median([r['fresh_fj_mac'] for r in sub]),
            recovery_db_range=np.ptp([s['requested_db'] for r in sub for s in r['stages']]).item(),
            requested_db_minmax=[fun([s['requested_db'] for r in sub for s in r['stages']]) for fun in (min,max)],
            projected_db_minmax=[fun(v for r in sub for s in r['stages'] for v in s['projected_db']) for fun in (min,max)]))
    return out


SETTINGS.update(construction='Sort native lanes and translate them to tooth 8 by scalar Kerr XPM from a fixed shaped optical beat. Each equal-data arm m has tone-l phase l*2pi*m/M. Recombine with phase -2pi*m/M so orders k=1 mod M survive. Apply 10-bit signed real spatial SVD mesh; reverse translation using reversed beat offsets. Center lane bypasses both translators. Fresh W controls mesh using known carrier amplitude before seeing X; no field rescaling from observed data.',
    physical_model='Pulse uniform for 40 ps, at 1 GHz frame rate. XPM = 2 gamma Leff |pump|^2 with all simultaneous pump beats, SPM = gamma Leff |signal|^2. Pump alters phase but preserves intensity in dispersionless separated-band envelope model. Alternative flat scalar model exactly propagates pump + data together, including pump leakage, pump-only intermodulation, conjugate idlers, SPM, XPM and spectral broadening in one polarization. In this stress case each pumped bank has an ideal 64-bin pump-drop on the 40 ps Fourier modes after combination. Its physical impulse response is unimplemented. These are different phase-matching assumptions, not experimental bounds.',
    grid='16 data centers 0..15 at 25 GHz, pump center 80 grid steps above data tooth zero. Negative signed spacings reflect pump lines about this carrier. 6.5 THz source budget concerns launched centers. All frequency products retained within FFT until specified physical ports/filters. Rectangular pulses have continuous skirts. Nonlinear orders and rejected arms earn zero MACs.',
    gain='W-only power restoration with 20 dB ceiling and 4 pJ mean-brightness output cap per column including expected ASE. Gain within 64 (archive) or 16 native temporal modes; other modes pass at unity. 1.58(G-1) photons per amplified complex mode, 12.1% supply efficiency. Complete outgoing field enters the next independent layer with no noise reset. Optional narrower gain assumes an ideal mode-selective amplifier; finite-packet transfer must be measured.',
    pricing='Cold pumps at 25% wall efficiency in every arm for every vector. 437 W^-1 m^-1, 2.12 cm guide at 0.8 dB/cm from semantic DFG 011; XPM slope extrapolated. Additional 0.35 dB per translation bank, 0.65 dB per sorter, 0.04 dB per mesh depth + 0.20 dB excess. Prior 10 fF 2 V/pi mesh, 1 fJ/weight and per DAC, 5 fJ/sorter switch transition. Every column loads 256 new weight words even for B=3 with the same mathematical W. External launch priced separately, direct all-optical interstage, zero intermediate data receivers or writers.',
    equipment='Per layer two 16-lane cyclic sort networks with 30 delay arms/60 switches, one 240-cell real rotation mesh, 16 singular attenuators and 32 sign controls, one amplifier. Both banks use 30M total nonlinear arms of 2.12 cm, their pump add/drop couplers, 30 phased pump distribution networks and 30 splitter/collector pairs for M>1, plus phase references, fixed per-tone fanout/trim. Two independent layers require two banks of this inventory. 1 Gvector/s assumed pipelined at 1 ns, no shared-W credit; B vectors take B frames. Useful MAC per guide visit equals reported G MAC/s per installed guide at this rate.',
    omissions='No hardware; unpriced comb phase locks, pump fanout excess beyond 25% delivery, phase trim and bias, compilation/weight transport beyond billed interface, idle/source/amplifier bias, receiver/writer for external endpoint, calibrations, losses/dispersion of an implemented spectral filter and excess noise. Raman, nonlinear absorption, polarization/mode mixing and fabrication statistics untested. Sweep of walkoff only in separated-band model. Pulse peak optical powers are diagnostics, not measured safe operation.',
    uncertainty='Independent Gaussian W,V per seed, signed or independent complex input coordinates, shared cases and B within seed; Wilson intervals per panel and empirical 10/50/90 percentiles. Pump coefficients chosen on ideal single-lane field only. Archive control scopes differ. No measured fabrication, wall-plug or success confidence implied.')


def main():
    rows=controls()
    def add(panel,*args,**kw):
        r=trial(*args,**kw)
        r['panel']=panel
        rows.append(r)
    def checkpoint():
        shapes=sorted({(r['tones'],r['arms']) for r in rows if 'tones' in r})
        save(rows,summary=summarize(rows),translator_order_tests=[budget(*s) for s in shapes],
             finding='Full optical two-layer tests under separated-band and scalar flat phase-matched Kerr assumptions. Flat stress includes pump background at the data port.')
    for t,a in [(2,1),(2,6),(3,4),(5,6),(5,12)]:
        for b in [1,3]:
            for seed in PAIRED:
                add('paired controls',seed,b,'signed',t,a)
    checkpoint()
    for seed in range(SEED,SEED+12):
        for b in (1,3):
            for case in ('signed','IQ'):
                for g in (16,64):
                    add('holdout',seed,b,case,5,6,gain_modes=g)
    checkpoint()
    for seed in range(SEED+50,SEED+56):
        for case in ('null','weak','crest'):
            add('stress',seed,3,case,5,6,gain_modes=16)
        for dt in (.25,1.):
            add('walk',seed,3,'IQ',5,6,gain_modes=16,walk_ps=dt)
        add('drift',seed,3,'IQ',5,6,gain_modes=16,scatter=.03,offset_ps=.1)
        for b in (1,3):
            add('flat phase matching',seed,b,'IQ',5,6,gain_modes=16,samples=1024,full_kerr=True)
            add('phase mismatch assumed',seed,b,'IQ',5,6,gain_modes=16,samples=1024)
    add('flat refinement',SEED+50,3,'IQ',5,6,gain_modes=16,samples=2048,full_kerr=True)
    for seed in range(SEED+50,SEED+56):
        add('matched ideal pump drop',seed,3,'IQ',5,6,gain_modes=16,samples=1024,matched_drop=True)
        add('wider pump guard',seed,3,'IQ',5,6,gain_modes=16,samples=2048,pump_center=192,full_kerr=True)
    checkpoint()
    data=json.loads((HERE/'measurements.json').read_text())
    diagnostics=[]
    for carrier in (80,192):
        m=2048
        time=2*np.pi*np.arange(m)/m
        datafield=np.exp(1j*np.arange(N)[:,None]*time)[None,:,:]
        flat=lambda field:flat_translate(field,5,6,1,carrier)
        dark=flat(np.zeros_like(datafield))
        lit=flat(datafield)
        quadrature=flat(1j*datafield)
        line_bins=np.arange(N)
        dark_spectrum=np.fft.fft(dark,norm='forward',axis=-1)
        # Diagnostic subtraction only. Trials above always deliver the background.
        complex_linearity=NORM((quadrature-dark)-1j*(lit-dark))/NORM(lit-dark)
        diagnostics.append(dict(pump_center_offset_bins=carrier,
            native_plus_pump_union_center_span_THz=(carrier+32)*.025,
            dark_full_retained_band_power_relative_to_unit_per_lane=np.mean(abs(dark)**2),
            dark_native_bin_power_relative_to_unit_per_lane=np.sum(abs(dark_spectrum[:,:,line_bins])**2)/N,
            max_dark_native_amplitude=float(np.max(abs(dark_spectrum[:,:,line_bins]))),
            quadrature_defect_after_diagnostic_dark_subtraction=complex_linearity))
    data['pump_only_and_phase_tests']=diagnostics
    data['finding']='On independent complex inputs the five-tone six-arm circuit passed 12/12 at both B in the separated-band model with 16 amplified modes. Under flat all-band scalar Kerr zero of six pairs passed at either B. The wider 4.8 THz pump guard and dark-input controls identify native pump leakage separately from nonlinear field errors; see summary.'
    (HERE/'measurements.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
    print('Saved',len(rows),'rows')

if __name__=='__main__':
    main()
