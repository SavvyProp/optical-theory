"""Flat-QPM, pump-depleted double DFG on a native comb.

Run with OPENBLAS_NUM_THREADS=1 and the campaign Python, using -B.
Fourier series represent one periodic 40 ps matched window. All nonlinear
mixing is done before filtering. W and X use row/column mathematical order,
except that the batch of optical input fields is stored as B by N.
"""
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.special import ellipj

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
ARCHIVE_SCALE = PROJECT / 'results/native-width-comparison/round-001/scaling.json'
SEED = 26112603
PITCH = 25.0
M = 60_000
TI = TO = 0.8
NSP = 1.58
WALL_PUMP, WALL_SIGNAL, WALL_AMP = .25, .4, .121
SIGNAL_PJ = 6.62607015e-34 * 299792458 / 1.54e-6 * 1e12
PUMP_PJ = 2 * SIGNAL_PJ
MIRROR = np.arcsinh(1.)
CAPS = [64, 128, 256, 516]


def temporal(taps, length):
    return np.fft.ifft(taps, n=length, axis=-1, norm='forward')


def spectral(field):
    return np.fft.fft(field, axis=-1, norm='forward')


def rms(a):
    return float(np.sqrt(np.mean(abs(a)**2)))


def relative(a, b):
    return rms(a-b) / max(rms(b), 1e-30)


def native_diagnostics(y, t):
    gain = np.vdot(t, y)/max(np.vdot(t, t).real, 1e-30)
    return dict(relative_complex_rms=relative(y, t), absolute_complex_rms=rms(y-t),
                target_rms=rms(t), in_phase_error_rms=rms((y-t).real),
                quadrature_error_rms=rms((y-t).imag),
                projected_field_gain_real=float(gain.real),
                projected_field_gain_imag=float(gain.imag),
                actual_over_target_power_db=float(20*np.log10(max(rms(y)/rms(t), 1e-30))))


def matched_kernel(p):
    mag = abs(p)
    return p*np.sinh(mag)/np.maximum(mag, 1e-100)


def compile_rows(w, method, gain):
    """Each real row has N coefficients on a row-specific shifted carrier grid."""
    n = len(w)
    target = np.sqrt(n/(gain*TI*TO))*w
    norm = np.linalg.norm(target, axis=1, keepdims=True)
    initial = target * np.arcsinh(norm)/np.maximum(norm, 1e-100)
    if method == 'selective':
        taps, evaluations = initial, 0
    else:
        # Gradient of mean_t cosh(|p|) - <target,taps> is the projected
        # full-band sinh kernel minus target. The Hessian is >= I in this
        # Fourier normalization, including at zero. Real coefficients suffice
        # for real W by time-reversal symmetry. No input columns in the fit.
        def value_and_gradient(flat):
            v = flat.reshape(w.shape)
            p = temporal(v, 4*n)
            val = (np.cosh(abs(p))-1).mean(axis=-1).sum() - np.sum(target*v)
            gradient = spectral(matched_kernel(p))[:, :n].real - target
            return val, gradient.flatten()
        fit = minimize(value_and_gradient, initial.ravel(), jac=True, method='L-BFGS-B',
                       options={'maxiter': 90, 'ftol': 4e-15, 'gtol': 2e-9})
        taps, evaluations = fit.x.reshape(w.shape), int(fit.nfev)
    kernel = spectral(matched_kernel(temporal(taps, 8*n)))
    return taps, dict(evaluations=evaluations, undepleted_complete_basis_error=
                      relative(kernel[:, :n], target),
                      undepleted_spontaneous_photons_per_selected_row=np.sum(abs(kernel)**2,axis=1))


def response(p, x, photon_scale):
    """Idler in the signal coordinate units of x. All entries mix simultaneously.

    With time-sample initial amplitudes p0, s0 and zero idler, phase stripping
    reduces the three-wave equations to P'=-SI, S'=PI, I'=PS. The elliptic
    solution is I/s0 = (p0/u) sn(u|m)/dn(u|m), u²=p0²+s0², m=p0²/u².
    photon_scale converts one native coordinate into dimensionless amplitude.
    """
    s2 = abs(x)**2*photon_scale**2
    p2 = abs(p)**2
    u = np.sqrt(p2+s2)
    m = p2/np.maximum(u*u, 1e-100)
    sn, _, dn, _ = ellipj(u, np.clip(m, 0., 1.))
    return p*np.conj(x)*sn/np.maximum(u*dn, 1e-100)


def check_solution():
    errors = []
    for a, b in ((.1,.02), (1.4,.6), (2.3,5.), (.5,16.), (3.,1e-5)):
        def rhs(z, y):
            p,s,i = y
            return [-s*i,p*i,p*s]
        ode = solve_ivp(rhs,[0,1],[a,b,0],method='DOP853',atol=2e-13,rtol=2e-12)
        errors.append(float(abs(response(a, b, 1)-ode.y[-1,-1])))
    assert max(errors) < 1e-10
    return max(errors)


class Layer:
    def __init__(self, taps, slopes, oversample, gain):
        self.gain = gain
        self.n = len(taps)
        self.length = self.n*oversample
        self.p = temporal(taps, self.length)
        kr, km = slopes
        self.rs = np.sqrt(kr*M*PUMP_PJ)
        self.ms = np.sqrt(km*M*PUMP_PJ)
        self.row_pj = np.sum(taps**2,axis=1)/kr
        self.mirror_pj = float(MIRROR**2/km)
        # Excess light for a coherent input from a linearized, fixed-pump
        # Bogoliubov model. Parseval includes all signal vacuum bands.
        nrow = np.mean(abs(matched_kernel(self.p))**2, axis=1)
        self.noise = gain*(1+TO*nrow)+NSP*(gain-1)

    def run(self, x):
        n, length = self.n, self.length
        idx = np.arange(n)
        # The local idler origin in row r is j=N-1-r. The desired product
        # is its DC bin. Do not filter the interaction Hamiltonian.
        outputs, fractions, depletion, mirror_load, mirror_leak, emitted = [], [], [], [], [], []
        for field in x:
            signal = temporal(field, length)*np.sqrt(TI/n)
            idler = response(self.p, signal, self.rs)
            picked = idler.mean(axis=1)
            raw = np.mean(abs(idler)**2,axis=1)
            fractions.append(np.sum(abs(picked)**2)/max(raw.sum(),1e-100))
            depletion.append(raw*self.rs**2/np.maximum(np.mean(abs(self.p)**2,axis=1),1e-100))
            emitted.append(raw.sum()*M)
            # WDM keeps exactly one frequency in each row. The whole signed
            # comb, in reverse frequency order, seeds the common conjugator.
            bus = temporal(picked[::-1]*np.sqrt(TO),length)
            mirror = response(MIRROR,bus,self.ms)
            coeff = spectral(mirror)
            # Local mirror idler origin f0+(N-1)*pitch, so bins -(N-1)..0.
            native = coeff[idx-(n-1)]
            mirror_load.append(np.mean(abs(mirror)**2)*self.ms**2/MIRROR**2)
            mirror_leak.append(max(0.,1-np.sum(abs(native)**2)/max(np.mean(abs(mirror)**2),1e-100)))
            outputs.append(np.sqrt(self.gain)*native)
        dep = np.asarray(depletion)
        assert max(dep.max(),max(mirror_load)) < 1+1e-8
        return np.asarray(outputs),dict(
            selected_fraction_of_all_stimulated_row_idler_energy=float(np.mean(fractions)),
            total_stimulated_row_idler_photons_per_vector_mean=float(np.mean(emitted)),
            maximum_row_pump_photon_depletion_fraction=float(dep.max()),
            median_row_pump_photon_depletion_fraction=float(np.median(dep)),
            maximum_mirror_pump_photon_depletion_fraction=float(max(mirror_load)),
            maximum_mirror_idler_energy_outside_native_band=float(max(mirror_leak)))


def rails(layer, x, y):
    n = layer.n
    gain = layer.gain
    coherent = M*SIGNAL_PJ*np.sum(abs(y)**2,axis=1)
    # The amplifier must supply its output increment on the (conditional)
    # stimulated field, the amplified incoming excess, and its own ASE.
    pre_ex = (layer.noise-NSP*(gain-1))/gain
    amp_ex = (gain-1)*np.sum(pre_ex+NSP)*SIGNAL_PJ
    amplifier = np.maximum(50., ((1-1/gain)*coherent+amp_ex)/WALL_AMP)
    per_vector = dict(programmed_row_pump_light=layer.row_pj.sum()/WALL_PUMP,
                      one_fixed_mirror_pump=layer.mirror_pj/WALL_PUMP,
                      native_data_light=np.mean(np.sum(abs(x)**2,axis=1))*M*SIGNAL_PJ/WALL_SIGNAL,
                      input_drivers=.05*n, fresh_pump_settings_at_1fj_each=.001*n*n,
                      shared_amp_at_1gvec_s=amplifier.mean(), locks_controls_at_1gvec_s=10.)
    return dict(rails_wall_pj_per_vector={k:float(v) for k,v in per_vector.items()},
                fresh_fj_mac=1000*sum(per_vector.values())/n**2,
                fresh_wall_pj_for_B_columns=len(x)*sum(per_vector.values()),
                pump_and_added_coherent_light_only_fj_mac=1000*(per_vector['programmed_row_pump_light']
                    +per_vector['one_fixed_mirror_pump']+(1-1/gain)*np.mean(coherent)/WALL_AMP)/n**2,
                coherent_native_output_pj_per_vector=float(coherent.mean()),
                delivered_row_pump_pj_per_vector=float(layer.row_pj.sum()),
                maximum_delivered_single_row_pump_pj=float(max(layer.row_pj)),
                delivered_common_mirror_pump_pj_per_vector=layer.mirror_pj)


def resources(n, b):
    teeth = 2*n-1
    return dict(R=n,K=n,B=b,useful_real_macs=n*n*b,outputs=n*b,
                fresh_operand_weight_coefficients=n*n, charged_weight_settings=n*n*b,
                fresh_coefficient_rate_per_second_at_1gvec_s=n*n*1e9,
                read_schedule='One new optical program pulse in every row per column, sequential 1 ns frames.',
                visits=b*(n+1), row_visits=n*b, mirror_visits=b,
                useful_macs_per_total_guide_visit=n*n/(n+1),
                installed_nonlinear_guides=n+1, conditional_gmac_s_per_installed_guide=n*n/(n+1),
                pump_teeth_per_row=n,fixed_mirror_tones=1,distinct_blue_pump_grid_teeth=teeth,
                pump_union_span_thz=(teeth-1)*PITCH/1000,
                source_caps_within_6p5thz=[c for c in CAPS if teeth<=c and (teeth-1)*PITCH<=6500],
                native_input_output_teeth=n,native_span_thz=(n-1)*PITCH/1000,
                row_first_order_interactions_per_vector=n**3,
                conjugator_first_order_interactions_per_vector=n,
                row_first_order_raw_idler_bins_per_guide=teeth,
                row_first_order_idler_union_bins=3*n-2,
                row_first_order_raw_idler_span_thz=(teeth-1)*PITCH/1000,
                row_first_order_idler_union_span_thz=(3*n-3)*PITCH/1000,
                parts_per_layer={'parallel_row_DFG_guides':n,'shared_conjugator_guide':1,
                    'pump_injection_ports':n+1,'pump_rejection_paths':n+1,'row_line_selectors':n,
                    'WDM_mux':1,'native_band_filter_after_mirror':1,'native_comb_amplifier':1,
                    'input_fanout_1_to_N':1,'programmable_row_pump_ports':n,'row_pump_setpoints':n*n,
                    'input_modulator_channels':n,'interstage_receivers':0,'output_writers':0,
                    'fixed_doubled_frequency_reference':1})


def sample_noise(noise, shape, rng):
    return (rng.normal(size=shape)+1j*rng.normal(size=shape))*np.sqrt(noise/(2*M))


def probe(n, seed, method, slopes, gain, oversample=8, varied_norms=False):
    rng = np.random.default_rng(np.random.SeedSequence([seed,n]))
    w,v = rng.normal(size=(2,n,n))
    w /= np.linalg.norm(w,axis=1,keepdims=True)
    v /= np.linalg.norm(v,axis=1,keepdims=True)
    if varied_norms:
        # Preserve ensemble brightness while testing independent, unequal
        # row gains without feeding any row norms into the output decoder.
        for mat in (w,v):
            scale=rng.uniform(.25,1.75,n)
            mat *= (scale/rms(scale))[:,None]
    real = rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n))
    quad = (real+1j*rng.uniform(-np.sqrt(3),np.sqrt(3),real.shape))/np.sqrt(2)
    # Dense worst-cancellation direction kept within the usual signed input range.
    _,_,vh = np.linalg.svd(w)
    near_null = vh[-1]*np.sqrt(3)/max(abs(vh[-1]))
    adversaries = np.stack([near_null, np.ones(n)])
    a, ca = compile_rows(w,method,gain)
    b, cb = compile_rows(v,method,gain)
    l1,l2 = (Layer(t,slopes,oversample,gain) for t in (a,b))
    entries=[]
    for kind, x in [('signed_dense',real),('two_quadratures',quad),('stress',adversaries)]:
        t = x@w.T
        u = t@v.T
        y,s1 = l1.run(x)
        z,s2 = l2.run(y)
        noise_rng = np.random.default_rng(np.random.SeedSequence([seed,n,224,{'signed_dense':0,'two_quadratures':1,'stress':2}[kind]]))
        yn = y+sample_noise(l1.noise,y.shape,noise_rng)
        zn,_ = l2.run(yn)
        zn += sample_noise(l2.noise,zn.shape,noise_rng)
        # Complex RMS expected with fresh, fixed-pump excess noise at both
        # stages and the intended linear propagation W2 for that noise only.
        pair_var = (l2.noise+(v*v)@l1.noise)/M
        singles = [0,1] if kind=='stress' else [0,slice(None)]
        for sel in singles:
            xx,yy,tt,zz,uu,zzn = [np.atleast_2d(i[sel]) for i in (x,y,t,z,u,zn)]
            bb = len(xx)
            category = (['near_null','all_teeth_in_phase'][sel] if kind=='stress' else kind)
            # Recompute physical accounting for a one-column row, not just its error.
            local1,local2 = (s1,s2) if bb==len(x) else (l1.run(xx)[1],l2.run(yy)[1])
            first_cost=rails(l1,xx,yy)
            second_cost=rails(l2,yy,zz)
            second_rails=second_cost['rails_wall_pj_per_vector']
            second_increment=sum(val for key,val in second_rails.items()
                                 if key not in ('native_data_light','input_drivers'))
            cascade_pj=first_cost['fresh_wall_pj_for_B_columns']+bb*second_increment
            entries.append(dict(family='native double DFG', case=category,
                row_norms=('independent unequal' if varied_norms else 'unit'),
                stage1_row_norm_range=[float(z) for z in (np.linalg.norm(w,axis=1).min(),np.linalg.norm(w,axis=1).max())],
                two_matrix_useful_real_macs=2*n*n*bb, two_matrix_guide_visits=2*(n+1)*bb,
                two_matrix_installed_nonlinear_guides=2*(n+1),cascade_fresh_wall_pj_for_B_columns=cascade_pj,
                cascade_fresh_fj_per_useful_mac=cascade_pj*1000/(2*n*n*bb),
                evidence='conditional depleted flat-QPM periodic field simulation',seed=seed,
                compiler=method, row_kappa_per_pj=slopes[0],mirror_kappa_per_pj=slopes[1],
                **resources(n,bb), **first_cost,
                nominal_native_link_power_db=0., terminal_power_gain_db=float(10*np.log10(gain)),
                stage1=native_diagnostics(yy,tt),stage2_cascade=native_diagnostics(zz,uu),
                stage1_expected_complex_rms_with_excess_noise=float(np.sqrt(
                    rms(yy-tt)**2+np.mean(l1.noise)/M)/rms(tt)),
                stage2_expected_linearized_noise_plus_depleted_bias=float(np.sqrt(
                    rms(zz-uu)**2+np.mean(pair_var))/rms(uu)),
                stage2_sampled_full_noisy_complex_rms=relative(zzn,uu),
                cascade_absolute_complex_rms_with_sampled_noise=rms(zzn-uu),
                stage1_photon_flows=local1,stage2_photon_flows=local2,
                compiler_undepleted_basis_errors=[ca['undepleted_complete_basis_error'],cb['undepleted_complete_basis_error']],
                compiler_evaluations=[ca['evaluations'],cb['evaluations']],
                stage1_excess_noise_rms_native=float(np.sqrt(np.mean(l1.noise)/M)),
                stage2_weight_light_delivered_pj_per_matrix=float(l2.row_pj.sum())))
    return entries, (l1,l2,a,b,quad,adversaries)


def controls(n):
    source=json.loads(ARCHIVE_SCALE.read_text())
    ref=next(r for r in source['widths'] if r['width']==n)
    fwm=ref['serial_fwm_balanced']
    sfg=ref['sfg_grouped']['4']
    rows=[]
    for name,dat,res,noise in [('serial repeated-Hankel FWM',fwm,fwm['resources'],fwm['balanced_added_field_rms']),
                               ('grouped full-output SFG',sfg,ref['sfg_grouped_resources'],sfg['amplifier_only_field_rms'])]:
        rows.append(dict(family=name,evidence='archived matched partial electrical control',
            source='results/native-width-comparison/round-001/scaling.json',R=n,K=n,B=1,useful_real_macs=n*n,
            fresh_pump_and_signal_restoration_fj_mac=dat['electrical_fj_mac'],
            conditional_added_field_noise_only_rms=noise, pitch_ghz=PITCH,photons_per_unit=M,
            nominal_native_link_power_db=0., rate_gvec_s=1., resources=res,
            accuracy_scope='Balanced factors and a noise-only estimate; no arbitrary-target loaded cascade qualification.'
                if name.startswith('serial') else 'Worst unit-row pump normalization at 4x reference. Listed noise is amplifier only; no loaded cascade qualification.'))
    return rows


def simultaneous_witness(layer, seed):
    # With a single unit-modulus tooth the incident magnitude is constant in
    # time. The FFT of this one response gives every isolated-tooth matrix
    # element exactly, with the same pumps and the same per-tooth brightness.
    # Sum complex amplitudes from these isolated tests and compare with one
    # actual simultaneous incidence. All comparisons precede the mirror.
    n=layer.n
    c=np.sqrt(TI/n)
    isolated=spectral(response(layer.p,c,layer.rs))[:, :n]
    rng=np.random.default_rng(seed+300)
    results={}
    for name,x in [('signed_unit',rng.choice([-1.,1.],n)),
                   ('independent_unit_phases',np.exp(2j*np.pi*rng.random(n))),
                   ('all_in_phase',np.ones(n))]:
        full=response(layer.p,c*temporal(x,layer.length),layer.rs)
        actual=full.mean(axis=1)
        predicted=isolated@np.conj(x)
        results[name]=dict(relative_error_of_single_tooth_prediction=relative(actual,predicted),
            fraction_in_selected_row_lines=float(np.sum(abs(actual)**2)/
                                                 np.sum(np.mean(abs(full)**2,axis=1))))
    return results


def refinement(test, slopes):
    low1,low2,a,b,quad,stress=test
    high1,high2=(Layer(t,slopes,2*low1.length//low1.n,low1.gain) for t in (a,b))
    x=np.vstack((quad[:1],stress))
    y,_=low1.run(x)
    z,_=low2.run(y)
    yf,_=high1.run(x)
    zf,_=high2.run(yf)
    return dict(samples_per_n=[low1.length//low1.n,high1.length//high1.n],
                probes=['IQ','near_null','all_teeth_in_phase'],
                first_absolute_rms_native_by_probe=[rms(a-b) for a,b in zip(y,yf)],
                cascade_absolute_rms_native_by_probe=[rms(a-b) for a,b in zip(z,zf)])


def main():
    checks={'elliptic_vs_independent_ode_max_absolute_error':check_solution()}
    rows=[]
    configs=[(32,SEED,'inverse',(1.,1.),100.), (64,SEED,'inverse',(1.,1.),100.),
             (128,SEED,'selective',(10.,10.),100.),(128,SEED,'inverse',(10.,10.),100.),
             (128,SEED,'inverse',(1.,1.),100.),(128,SEED,'selective',(.5,.5),25.),
             (128,SEED,'inverse',(.5,.5),25.),(128,SEED,'inverse',(1.,.05),25.),
             (128,SEED,'inverse',(.5,.05),25.),(128,SEED+1,'inverse',(.5,.05),25.),
             (128,SEED+2,'inverse',(.5,.05),25.)]
    for n,seed,method,slopes,gain in configs:
        new,test=probe(n,seed,method,slopes,gain)
        rows.extend(new)
        main_row=next(r for r in new if r['case']=='signed_dense' and r['B']==4)
        print(n,seed,method,slopes, *[round(x,6) for x in (
            main_row['fresh_fj_mac'],main_row['stage1']['relative_complex_rms'],
            main_row['stage2_cascade']['relative_complex_rms'],
            main_row['stage2_expected_linearized_noise_plus_depleted_bias'])],flush=True)
        if n==128 and method=='inverse' and seed==SEED:
            checks['refine_'+str((slopes,gain))]=refinement(test,slopes)
            checks['simultaneous_'+str((slopes,gain))]=simultaneous_witness(test[0],seed)
    unequal,_=probe(128,SEED,'inverse',(.5,.05),25.,varied_norms=True)
    rows.extend(unequal)
    for n in (32,64,128):
        rows.extend(controls(n))
    settings=dict(seed=SEED, native_pitch_ghz=PITCH, packet_ps=40., frame_ps=1000.,
        native_photons_per_squared_unit=M, center_nm=1540., pump_photon_energy_pj=PUMP_PJ,
        terminal_power_gains=[25.,100.], TI=TI, TO=TO, n_sp=NSP, wall_to_delivered_pump=WALL_PUMP,
        wall_to_delivered_data=WALL_SIGNAL, wall_to_added_amp_light=WALL_AMP,
        loaded_gain_success='No output rescaling. Compare with y=Wx at the original field scale. Target one- and two-stage relative complex RMS <=0.10.',
        uncertainty='Kappa in pJ^-1 is hypothetical. Samples are deterministic seeded ensembles, not device measurements. Excess-noise estimates assume fixed pumps and independent Gaussian thermal excess. Sampled noisy cascade propagates noise as field through the nonlinear second layer, then draws second-stage noise. Expected pair metric uses target W2 for noise transport. All RMS includes both quadratures; input/output coherent shot noise is not double counted. Vacuum half-photon heterodyne measurement noise is omitted.',
        port='Type-II nondegenerate DFG in distinct signal/idler rails near 1540 nm, driven by a doubled-frequency comb. Row r pumps f_i+f_(N-1-r). Select line N-1-r only after each row guide. Common fixed pump 2*f0+(N-1)*pitch maps j to N-1-j and conjugates again. Native-band filtering before gain. Both rails of each guide have flat unlimited bandwidth in the model; FFT grid refinement tests numerical error, not material bandwidth.',
        scale='Arbitrary real W maps directly to the target coefficients, including row scale. Test matrices have independently drawn signed Gaussian directions, full rank, with unit row norms in the control comparison. The unequal-norm test multiplies those directions by independent gains and fixes only the overall RMS row norm. Larger norms require higher pump energy, gain and dynamic range. Independent columns are sent in separate time slots. The primary case charges a new W per B=1 call. Three independent matrix pairs are used at the (0.5,0.05)/pJ 14 dB operating point. The two-quadrature diagnostic is scored at the same R*K*B convention as signed-real workloads.',
        pump_compiler='Selective control uses each row as a single Schmidt mode. Inverse minimizes mean_t cosh(|p(t)|)-Re<target,p> over exactly N real pump coefficients. Stationarity makes the first N Fourier coefficients of p*sinh(|p|)/|p| equal target. Strict convexity/coercivity give a unique solution in the discretized undepleted model. Time-domain pump depletion uses the actual complete input, including the first stage Q field on the cascade.',
        optics='Columns are simultaneous across all K input teeth and N row guides. Row pump tooth carrier grid shifts from guide to guide. Lossless distinct-color WDM selection plus TO total pre-mirror power transmission. Ideal native-band output filter, no additional insertion. Higher-order idler sidebands extend past the listed first-order spans. The dense field model combines frequency-degenerate terms coherently and includes their back-conversion.',
        price='Primary standalone fresh-W, B=1. For B>1 the same W is applied but every pulse and every setting is charged cold at every column. One full matrix per layer, no pump residence. Per-vector rails use the actual first-stage coherent output at the stated 1 Gvector/s; floor 50 mW shared amplifier and 10 mW locks. Fresh electronic pump setting is an assumed 1 fJ per real coefficient. No terminal electrical detection or output writer on the native optical interface. The two-layer ledger sums both independent programs, mirrors, amplifiers and controls, with the first layer directly illuminating the second. A second physical layer duplicates the optical compute parts. Electronic ingress modulators are required only once. No double charge of first output as newly written data in the field cascade.',
        omitted='Electronic fetching, nonlinear convex optimization and DAC/shaper bandwidth beyond the 1 fJ setting allowance, idle bias beyond 60 mW, actual filter/comb impulse response, dispersion, non-flat phase match, QPM bandwidth, timing, pump quantum fluctuations, pump phase/RIN, total spontaneous pump depletion (a physical finite phase-matching bandwidth is required for this quantity) and quantum noise under depletion, gain compression, RF, unallocated control and packaging. 1 ns recovery and new mask throughput are assumptions. Different kappa for the common mirror can be realized conditionally by a shorter device or weaker mode overlap. At constant rotation the lower kappa requires more pump photons and reduces depletion. Pumps are taken undepleted only in compilation and excess-noise estimation.',
        sources=['results/multiplier-3h/research-brief.md','design/coherent.md',
                 'archive/2026-11-25-mvm/notes/hankel_product_dfg.py',
                 'archive/2026-11-25-mvm/notes/scattering_multipliers.md',
                 'results/multiplier-3h/semantic/dfg-fwm/002.json',
                 'results/multiplier-3h/semantic/sfg/inverse_program.py',
                 'results/native-width-comparison/round-001/scaling.json'],
        prior_feedback='The direct-row DFG estimate required intraguide rejection. The width-128 Bragg-scattering checkpoint study found 3.891x available photons required on its worst aligned load. Here the exact three-field Manley-Rowe solution caps depletion even for the all-in-phase comb; the source is charged for full fresh pulses.')
    data=dict(settings=settings,checks=checks,rows=rows)
    (HERE/'measurements.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
