"""Two conjugating Hankel FWM visits with a fixed phase-coded intermediate comb."""
import json
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.linalg import svd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARCH = HERE.parent
N, SEED, BRIGHT = 16, 131126, 60000
PITCH, T = 25., 40.
PHOTON_PJ = 6.62607015e-34 * 299792458 / 1540e-9 * 1e12
ETA_AMP = .121
SEEDS = [12112773,12112774] + list(range(SEED+1, SEED+11))
NORM = np.linalg.norm
def save(rows, **extra):
    payload = dict(seed=SEED, settings=SETTINGS, rows=rows, **extra)
    (HERE/'measurements.json').write_text(json.dumps(payload, indent=1, allow_nan=False)+'\n')

SETTINGS = dict(width=N,pitch_GHz=PITCH,period_ps=T,frame_ps=1000,photons_per_unit=BRIGHT,
    seeds=SEEDS,source_span_limit_THz=6.5,pump_tooth_caps=[64,128,256,516],
    evidence='Algebraic compiler and conditional optical model; no device measurements.',
    archive='design/hankel-systems.md and archive/2026-11-25-mvm/notes/scattering_multipliers.md: flat intermediate filter produces a telescoping displacement, restricting gain. The width-64 archive reported -47.19 dB median useful gain and 61.82% one-stage noise at its own operating point.',
    numerical_parent='models/search_pair_bounds.py and live controls128 trial 57fa4cbfdf339b20: a width-128 two-Hankel sum screened at 71.84 fJ/MAC and 64.35% RMS, only an optical restoration and pump lower bound.',
    compiler='Each layer lifts Q[a,b] to W[i,j]=sum_k mask[k]*Q[i+k,j+k]. Minimize nuclear norm of the lift by affine projection and singular-value shrinkage. SVD gives pump pairs. Restore signs with the two conjugations. All programming uses only the current supplied W.',
    compare='Same fresh W,V and X per seed as the archived controls when seeds match. IQ and signed cascades use the unprojected quadratures of the retained native comb.')
def operands(seed,b,case):
    rng=np.random.default_rng(np.random.SeedSequence([seed,N]))
    w,v=rng.normal(size=(2,N,N))/np.sqrt(N)
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(b,N))
    if case!='signed':
        x=(x+1j*rng.uniform(-np.sqrt(3),np.sqrt(3),(b,N)))/np.sqrt(2)
    if case=='row_null':
        x-=(x@w[0])[:,None]*w[0]/(w[0]@w[0])
    return w,v,x

@lru_cache(None)
def operator(n,code):
    # Golay-Rudin-Shapiro sequence, fixed for every W and for both layers.
    k=np.arange(n)
    mask=np.ones(n) if code=='flat' else np.array([(-1)**int(j & (j>>1)).bit_count() for j in k],float)
    i,j,t=np.indices((n,n,n))
    m=2*n-1
    A=coo_matrix((mask[t].ravel(),((n*i+j).ravel(),((i+t)*m+j+t).ravel())),shape=(n*n,m*m)).tocsr()
    return A,splu((A@A.T).tocsc()),mask

def lifted(w,code,iterations=120,slots=None):
    n=len(w); m=2*n-1
    A,gram,mask=operator(n,code)
    def corr(d): return (A.T @ gram.solve(d)).reshape(m,m)
    z=corr(w.ravel()); u=np.zeros_like(z)
    # Scaled ADMM. The projection's multipliers also yield a valid dual bound.
    threshold=.18
    lower=0.
    for it in range(iterations):
        a,s,b=svd(z-u,full_matrices=False,check_finite=False)
        p=(a*np.maximum(s-threshold,0.))@b
        trial=p+u
        lam=gram.solve(w.ravel()-A@trial.ravel())
        step=(A.T@lam).reshape(m,m)
        z=trial+step
        u=p+u-z
        if it==iterations-1 or (it+1)%30==0:
            lower=max(lower,float(w.ravel()@lam/NORM(step,2)))
    a,s,b=svd(z,full_matrices=False)
    upper=float(sum(s))
    if slots is None:
        slots=m
    # At fixed branch count alternate projection onto rank<=slots and exact W.
    for _ in range(90):
        q=(a[:,:slots]*s[:slots])@b[:slots]
        err=w.ravel()-A@q.ravel()
        if NORM(err)<1.e-9*NORM(w): break
        z=q+corr(err)
        a,s,b=svd(z,full_matrices=False,check_finite=False)
    a,s,b=a[:,:slots].T,s[:slots],b[:slots]
    ij=np.add.outer(np.arange(n),np.arange(n))
    term=(a[:,ij]*mask)@b[:,ij]
    assembled=np.einsum('p,pij->ij',s,term)
    return (a,s,b,mask), dict(code=code,slots=len(s),dual_bound=lower,feasible_full_rank_upper=upper,
        pump_norm_cost=sum(s),flat_displacement_nuclear_bound=sum(svd(w[1:,1:]-w[:-1,:-1],compute_uv=False)),
        basis_relative_rms=NORM(assembled-w)/NORM(w),ideal_collector_power_fraction=NORM(assembled)**2/(len(s)*np.sum((s[:,None,None]*term)**2)))

def pilot():
    rows=[]
    for seed in SEEDS[:2]:
        w,v,x=operands(seed,3,'IQ')
        for code in ('flat','coded'):
            for width in (9,31):
                p,a=lifted(w,code,slots=width)
                rows.append(dict(role='compiler pilot',seed=seed,**a))
    save(rows,finding='Fixed intermediate binary phase and flat control were compiled against identical supplied dense W. The dual bound and direct basis error are in each row.')
    return rows


import importlib.util

def archived_six():
    spec=importlib.util.spec_from_file_location('round_six',ARCH/'round-0006/probe.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

R6=archived_six()
LENGTH=np.arcsinh(np.sqrt(.468))/.05
PW=.05*np.sqrt(1.2)
PR=.05/np.sqrt(1.2)
BRANCHES=9
AMPLITUDE=10**(-(.6+.6+.5)/20)  # source splitter excess, collector excess, intermediate shaper
UNIT=np.sqrt(BRIGHT*PHOTON_PJ/T)
def fft(x):return np.fft.fft(x,axis=-1,norm='forward')
def wave(x):return np.fft.ifft(x,axis=-1,norm='forward')
def launch(x,m):
    spec=np.zeros((*x.shape[:-1],m),complex)
    spec[...,:x.shape[-1]]=x
    return wave(spec)
def weak(p,ref):
    total=abs(p)**2+ref**2
    rate=np.sqrt((abs(p*ref)**2-(total/4)**2).astype(complex))
    sinhc=np.ones_like(rate)
    np.divide(np.sinh(LENGTH*rate),rate*LENGTH,out=sinhc,where=abs(rate)>1.e-12)
    return -1j*p*ref*LENGTH*sinhc*np.exp(-.75j*LENGTH*total)

@lru_cache(maxsize=100)
def program(seed,stage,code):
    w,v,_=operands(seed,1,'signed')
    return lifted((w,v)[stage],code,slots=BRANCHES)

def shape(taps,m,power,correct,half):
    # Solve the zero-data optical transfer in the time domain, then limit the physical source.
    ref=np.sqrt(PR*power)
    want=launch(taps,m)
    c=np.sqrt(.468)*power
    if correct:
        radii=np.linspace(0.,2.,15001)
        response=weak(radii,ref)
        amp=abs(response)
        # First turning point ends the single-valued, low-power solution.
        turns=np.flatnonzero(np.diff(amp)<=0.)
        end=turns[0]+1 if len(turns) else len(amp)
        target=c*abs(want)
        rho=np.interp(target,amp[:end],radii[:end])
        p=rho*np.exp(1j*(np.angle(-1j*want)-np.angle(weak(rho,ref))))
        clipped=float(np.mean(target>amp[end-1]))
    else:
        p=want*np.sqrt(PW*power)
        clipped=0.
    bins=np.fft.fftfreq(m)*m
    allowed=abs(bins-(N-1))<=half
    coeff=fft(p)*allowed
    # Independent signed I,Q nine-bit DACs relative to each shaped pulse's full scale.
    mx=np.maximum(abs(coeff.real).max(axis=1),abs(coeff.imag).max(axis=1))[:,None]
    scale=np.maximum(mx,1.e-12)/255
    coeff=(np.round(coeff.real/scale)+1j*np.round(coeff.imag/scale))*scale
    p=wave(coeff)
    wt=weak(p,ref)
    return p,ref,wt,clipped

def fields(y,target):
    diff=y-target
    norm=np.maximum(NORM(target,axis=1),1.e-20)
    z=np.sum(y*target.conj(),axis=1)/norm**2
    return dict(rms=NORM(diff)/NORM(target),per_column_rms=(NORM(diff,axis=1)/norm).tolist(),
        projected_gain_db=(20*np.log10(np.maximum(abs(z),1.e-20))).tolist(),
        projected_phase_rad=np.angle(z).tolist(),full_power_gain_db=(20*np.log10(NORM(y,axis=1)/norm)).tolist(),
        I_absolute_rms=np.sqrt(np.mean(diff.real**2)),Q_absolute_rms=np.sqrt(np.mean(diff.imag**2)),
        row_zero_absolute_rms=np.sqrt(np.mean(abs(diff[:,0])**2)))

def phase_filter(f,m,mask,phase_sigma,stop,errors):
    # Flat selected passband, uniform amplitude leak outside it; keep all simulated bins.
    h=np.full(m,10**(-stop/20),complex)
    h[:N]=mask*np.exp(1j*phase_sigma*errors)
    return f*h

def delay_mask(f, mask, phase_sigma, stop, errors, mode):
    # Two 64-arm delay-star networks in reciprocal order. The transfer of channel j
    # is its analysis array factor times the conjugate of that factor, after removal
    # of common delay. Sum all ports with their phase/attenuation settings.
    arms = 64
    m = f.shape[-1]
    assert m % arms == 0
    h = np.full(arms, 10**(-stop/20), complex)
    h[:N] = mask*np.exp(1j*phase_sigma*errors)
    impulse = np.fft.ifft(h)
    x = wave(f)
    y = np.zeros_like(x)
    for k in range(1-arms,arms):
        coefficient = (1-abs(k)/arms)*impulse[k%arms]
        shift = k*(m//arms)
        if mode == 'periodic':
            y += coefficient*np.roll(x,shift,axis=-1)
        elif shift>0:
            y[...,shift:] += coefficient*x[...,:-shift]
        elif shift<0:
            y[...,:shift] += coefficient*x[...,-shift:]
        else:
            y += coefficient*x
    return fft(y)

def test(seed,b,case,code='coded',correct=True,power=1.,loaded=False,m=256,steps=24,
         stop=60.,phase_sigma=.01,noise=True,filter_impl="ideal"):
    w,v,x=operands(seed,b,case)
    allfield=launch(x,m); target=x
    rng=np.random.default_rng(np.random.SeedSequence([seed,b,31]))
    stages=[]
    def cn(shape):
        return (rng.normal(size=shape)+1j*rng.normal(size=shape))/np.sqrt(2)
    for st,W in enumerate((w,v)):
        (a,s,d,mask),diag=program(seed,st,code)
        # Identical max shape gain at all branches, sqrt(s/sum s) field at each tree.
        split=np.sqrt(s/sum(s))[:,None,None]
        y=allfield[None,:,:]*split*UNIT*10**(-.6/20)
        shpwall=0.; refs=0.; clip=0.; projected=[]; peak=0.; meanpump=0.
        for k,taps in enumerate((d,a)):
            half=(63 if correct else N-1)
            p,ref,wt,cl=shape(taps,m,power,correct,half)
            clip=max(clip,cl)
            meanpump=max(meanpump,np.mean(abs(p)**2,axis=-1).max()*1000)
            peak=max(peak,np.max(abs(p)**2)*1000)
            shpwall+=T*np.mean(abs(p)**2,axis=-1).sum()/.25*b
            refs+=len(s)*1.2*T*ref**2/.25*b
            p=p[:,None,:];wt=wt[:,None,:]
            if loaded:
                f=R6.serial_propagate(p,ref,y,1.,steps=steps)
            else:
                f=wt*y.conj()
            if noise:
                # Added conjugator noise for a cold idler. One input vacuum unit per grid
                # mode (normal ordering); propagation of this noise is small-signal.
                vac=cn(f.shape)*np.sqrt(m*PHOTON_PJ/T)
                f+=wt*vac.conj()
            freq=fft(f)
            if k==0:
                projected.append(float(np.sum(abs(freq[:,:,:N])**2)/np.sum(abs(freq)**2)))
                phase_errors=rng.normal(size=N)
                if filter_impl=="ideal":
                    freq=phase_filter(freq,m,mask,phase_sigma,stop,phase_errors)
                else:
                    freq=delay_mask(freq,mask,phase_sigma,stop,phase_errors,filter_impl)
                y=wave(freq)*10**(-.5/20)
            else:
                pre=(freq*split).sum(axis=0)/UNIT*10**(-.6/20)
        # Fixed native output projector and rejection port. Carry finite leakage at unity
        # outside the active native amplifier, including full previous-stage leakage.
        pre[:,N:]*=10**(-stop/20)
        desired=(sum(s)/(.468*power**2*AMPLITUDE))**2
        gain=min(100.,max(desired,1.))
        stochastic=cn((b,N))*np.sqrt(1.58*(gain-1)/BRIGHT) if noise else 0.
        # A 4 pJ dynamic output ceiling per column includes expected in-band ASE.
        prepower=np.sum(abs(pre[:,:N])**2,axis=1)*BRIGHT*PHOTON_PJ
        q=N*1.58*PHOTON_PJ
        actual=np.minimum(gain,np.maximum(1.,(4.+q)/(prepower+q)))[:,None]
        ampwall=float(np.sum((actual[:,0]-1)*(prepower+(q if noise else 0.)))/ETA_AMP)
        pre[:,:N]=np.sqrt(actual)*pre[:,:N]+stochastic*np.sqrt((actual-1)/max(gain-1,1.e-20))
        allfield=wave(pre)
        target=target@W.T
        stats=fields(pre, np.pad(target,((0,0),(0,m-N))))
        count=2*half+1
        rails=dict(shaped_pump=shpwall,reference_pump=refs,recovery=ampwall,incoming_W=b*N*N*.001,
                   signed_IQ_pump_DAC=b*2*len(s)*count*.002,split_combine_angle_DAC=b*2*(len(s)-1)*.001)
        stages.append(dict(**stats,compiler=diag,rms_outside_native_in_target_units=NORM(pre[:,N:])/NORM(target),
              first_idler_in_native_power_fraction=projected[0],requested_recovery_db=10*np.log10(desired),
              applied_recovery_db=(10*np.log10(actual[:,0])).tolist(),fresh_pJ_by_rail=rails,
              fresh_fj_MAC=1000*sum(rails.values())/(b*N*N),maximum_mean_shaped_pump_mW=meanpump,
              maximum_instantaneous_shaped_pump_mW=peak,inverse_response_clipped_fraction=clip,
              out_native_energy_pJ=(np.sum(abs(pre[:,:N])**2,axis=1)*BRIGHT*PHOTON_PJ).tolist()))
    gate=all(max(st['per_column_rms'])<=.10 and max(abs(np.array(st['projected_gain_db'])))<=1.
             and st['requested_recovery_db']<=20. for st in stages)
    return dict(role='paired field test',seed=seed,B=b,case=case,code=code,drive='inverse' if correct else 'raw',
       filter_implementation=filter_impl,power_multiple=power,model='loaded' if loaded else 'small-signal',stop_dB=stop,phase_std_rad=phase_sigma,
       time_samples=m,RK_steps=steps,noise=noise,stages=stages,passed=bool(gate),R=N,K=N,useful_MACs_per_layer=N*N*b,
       incoming_unique_real_weights_per_layer=N*N,charged_real_weights_per_layer=N*N*b,output_native_complex_fields=N*b,
       guide_visits_per_layer=2*len(s)*b,installed_nonlinear_guides_per_layer=2*len(s),MACs_per_visit=N*N/(2*len(s)),
       GMAC_s_per_installed_guide=N*N/(2*len(s)),source_teeth_one_weight=count,stationary_reference_teeth=1,
       aligned_offset_count_including_separate_reference=count+1,pump_span_THz=(count-1)*PITCH/1000,
       source_ceiling_pass=[c for c in (64,128,256,516) if count+1<=c],native_span_THz=(N-1)*PITCH/1000,
       raw_first_order_idler_bins_from_native=count+N-1,raw_first_order_span_THz=(count+N-2)*PITCH/1000,
       first_order_triplets_for_native_incidence_per_layer=2*len(s)*count*N*b,
       fresh_fj_MAC=np.mean([z['fresh_fj_MAC'] for z in stages]),cascade_rms=stages[-1]['rms'])

def optical_pilot(rows):
    for code,correct,power in [('flat',False,1.),('coded',False,1.),('coded',True,1.),
                               ('coded',True,1.15),('coded',True,1.3)]:
        r=test(SEEDS[0],3,'IQ',code,correct,power,loaded=True,steps=32)
        rows.append(r)
        save(rows,finding='Optical pilot with the complete two-stage output; controls and subsequent independent seeds are identified separately.')
        print(code,correct,power,round(r['cascade_rms'],4),round(r['fresh_fj_MAC']),r['stages'][0]['requested_recovery_db'],flush=True)


def import_references():
    path=ARCH/'round-0012/measurements.json'
    data=json.loads(path.read_text())
    out=[]
    for r in data['rows']:
        if r.get('seed') not in SEEDS[:2] or r.get('B') not in (1,3):
            continue
        if r.get('role')=='fresh paired serial reference':
            out.append(dict(role='archived paired comparison',source='../round-0012/measurements.json',
                family=r['family'],policy=r['policy'],seed=r['seed'],B=r['B'],case='signed',
                R=N,K=N,useful_MACs_per_layer=N*N*r['B'],pitch_GHz=25,photons_per_unit=BRIGHT,
                gain_db=r['cascade_full']['projected_gain_db'],first_rms=r['first_native']['rms'],
                cascade_rms=r['cascade_full']['rms'],fresh_fj_MAC=r['partial_fj_mac'],
                guide_visits_per_layer=r['guide_visits_per_layer'],installed_guides=r['installed_guides_per_layer'],
                teeth=31,stage_max_gain_db=[s['max_applied_gain_db'] for s in r['stages']],
                scope=r['scope']))
        if r.get('role')=='matched wall grouped SFG':
            out.append(dict(role='archived paired comparison',source='../round-0012/measurements.json',family=r['family'],
                seed=r['seed'],B=r['B'],case='signed',pitch_GHz=25,R=N,K=N,photons_per_unit=BRIGHT,
                useful_MACs_per_layer=N*N*r['B'],cascade_rms=r['cascade_rms'],fresh_fj_MAC=r['fresh_fj_MAC'],
                stage_projected_gain_dB=[s['per_column_projected_gain_db'] for s in r['stages']],
                resources=r['resources'],guide_visits_per_layer=r['guide_visits'],scope=r['scope']))
    return out

def summary(rows):
    groups={}
    for r in rows:
        key=r.get('panel')
        if not key:continue
        group=(key,r['B'],r['case'],r['code'],r['drive'],r['power_multiple'])
        groups.setdefault(group,[]).append(r)
    ans=[]
    for key,rs in groups.items():
        count=len(rs);p=sum(r['passed'] for r in rs)/count
        z=1.96; den=1+z*z/count
        mid=(p+z*z/(2*count))/den
        width=z*np.sqrt(p*(1-p)/count+z*z/(4*count**2))/den
        ans.append(dict(panel=key[0],B=key[1],case=key[2],code=key[3],drive=key[4],power=key[5],
            n=count,passed=int(round(p*count)),wilson95_pass_fraction=[max(0.,mid-width),min(1.,mid+width)],
            cascade_rms_p10_median_p90=np.quantile([r['cascade_rms'] for r in rs],[.1,.5,.9]).tolist(),
            fresh_fj_MAC_p10_median_p90=np.quantile([r['fresh_fj_MAC'] for r in rs],[.1,.5,.9]).tolist(),
            requested_gain_db_range=[f(s['requested_recovery_db'] for r in rs for s in r['stages']) for f in (min,max)],
            measured_projection_db_range=[f(v for r in rs for s in r['stages'] for v in s['projected_gain_db']) for f in (min,max)],
            maximum_basis_rms=max(s['compiler']['basis_relative_rms'] for r in rs for s in r['stages'])))
    return ans

def main_panel():
    rows=json.loads((HERE/'measurements.json').read_text())['rows']
    rows.extend(import_references())
    SETTINGS.update(fresh_W='A new real dense W,V pair per seed. Normal entries with standard deviation 1/sqrt(16). Each B=3 batch is 3 independent optical vectors over 3 successive 1 ns frames. Charge reloading N² ordinary real weights and both sets of cold pump pulses each frame. No pump sharing credited. Two independent physical banks for the two-layer pipeline; 256B useful real MACs per bank, including I/Q diagnostics.',
        phase_code=operator(N,'coded')[2].astype(int).tolist(),
        spectral_plan='All offsets relative to pump-tap zero in each guide. Program covers -48..78 at 25 GHz after predistortion, or 0..30 raw. Stationary one-tooth reference at +98. Source union 3.65 THz corrected and 2.45 THz raw; enclosed grid positions 147 and 99, actually occupied 128 and 32 including reference. Data teeth start at -160, intermediate idler at +258. p+q-d takes two conjugations to recover data band in original order. Wide optical phase-matching across separated carrier families is required. Raw 142 idlers for one corrected pass from the native input, 3.525 THz; cascaded inter-family SPM/XPM sidebands can exceed this. Source does not have to emit those idlers.',
        inventory_per_layer=dict(nonlinear_guides=18,parallel_branches=9,data_splitter_tunables=8,collector_tunables=8,
             pump_shaper_ports=18,reference_injection_ports=18,intermediate_static_phase_masks_and_selectors=9,
             output_native_filter=1,output_amplifier=1,intermediate_amplifiers=0,
             phase_sensitive_data_receivers=0,comb_output_writers=0,
             timing='Parallel spatial branches, each with two sequential nondegenerate FWM guides and a fixed interstage wavelength demux, phase plate and remux. Out-of-band light is dumped. Tree paths are phase referenced. Each stage has one broadband 9-way programmable input splitter and one reciprocal collector. 1 Gvector/s conditional on 1 ns fresh reprogramming. Unused tree ports are vacuum.'),
        component_model='Period 40 ps, flat group delay and phase match; 0.6 dB excess per 9-way tree and 0.5 dB shaper insertion. 60 dB middle/out-of-band stop by default. Sixteen tracked native teeth with independent static 10 mrad RMS mask phase error common to the B columns. 9-bit symmetric real and imaginary spectral setting components. Two-pump four-envelope parametric FWM includes depletion, backconversion and scalar SPM/XPM via the same RK4 solver as archived serial. Constant effective interaction length asinh(sqrt(.468))/.05 in W^-1, W and photon-flux units at one representative wavelength. Packet has a single Fourier period with bandlimited multipliers. Ideal coherent steady-period Fourier filters model the mask; isolated-packet transients, drift, group delay and actual grating bandwidth are not qualified. Supercontinuum generation into other carriers and material dispersion omitted.',
        source='Raw unit-norm first/second taps. The corrected pump inverts the complex continuous-time undepleted transfer -i*p*q*L*sinhc(L*r)*exp(-.75i*L*S), where S=|p|²+q² and r²=|p*q|²-(S/4)². Keep the first monotone amplitude branch, truncate to 127 spectral taps, quantize, then propagate the full loaded four fields. Both designs use stationary references. Worst peak and packet-average power are recorded. 25% cold source efficiency for both pumps, 48 ps reference plus 40 ps programmed envelope. No physical reuse.',
        noise='Coherent input; circular spontaneous noise per conjugating visit using its small-signal transfer and one incident vacuum photon per temporal-Fourier mode (normal ordered coherent channel). Phase-insensitive terminal amp with nsp=1.58, 20 dB power gain cap, 4 pJ output cap and 12.1% net wall efficiency. Loaded quantum noise is a linearized surrogate; no detection is needed between layers. Interstage and final stopbands transmit finite fields which continue into stage 2.',
        ledger='Includes delivered shaped and reference pump energies, 1 fJ/ordinary incoming weight, 1 fJ per signed real or imaginary pump DAC setting, 1 fJ/splitter or collector angle and conditional recovered signal plus ASE. 60000 photons/unit at 1540 nm; external input launch excluded and no interlayer relaunch. External input may be added once as ||X||²*60000*photon_pJ/0.4. Energy of upstream numerical lift/SVD and time-domain inverse, DAC analog drivers, real shaper rejection or laser unused comb lines, RF/clock, static bias, calibration and path locks, optical filter excess beyond stated losses, cooling and idle gain excluded. Conditional fresh energy, not a facility power claim.',
        dual='A*lambda normalized by its spectral norm certifies <lambda,W>/||A*lambda||_2 <= optimum nuclear norm on EXACT W. Full-rank upper is affine feasible. Nine-slot singular truncation plus 90 alternating projections is approximate; report direct W basis residual. Flat and coded use identical nine branch slots, splitter shares s/sum(s), geometries and losses. Ideal full-rank exact lift always exists because each Toeplitz diagonal convolution has full row rank for nonzero mask endpoints. No nine-slot universality claim.',
        pass_gate='Both layers, all columns: unfitted complex full-output RMS <= 10%, abs(coherent projected gain) within +/-1 dB and requested gain <=20 dB. Full-field power gain and projected phase retained. No post-fit phase or gain, counters charge all R*K*B once per layer.',
        predeclared_panels='Candidate selected from 1 pilot matrix pair at B=3. Validation uses ten new pairs for each workload, one independent noisy realization per matrix-pair/workload. Shared matrices and seeds across workloads, not independent samples across columns, policies or cases. Additional first two archival seeds match signed W,V,X to the serial/grouped-SFG controls exactly. Wilson interval is descriptive under independent sampled pairs.')
    SETTINGS['control_boundary']='Archived serial uses flat native filters, 4 interleaved cores, 10 visits. Archive-power row sets Kerr=0; second operating point enables Kerr. Grouped circular SFG uses an ideal fold with native-only error and a different budget. Matched N/pitch/brightness and signed operands, budgets and physical exposure are reported separately.'
    for seed in SEEDS[:2]:
        for case,b in [('signed',1),('signed',3)]:
            for code in ('flat','coded'):
                r=test(seed,b,case,code,True,1.3,True)
                r['panel']='same operands as archived control'
                rows.append(r)
    save(rows,summary=summary(rows),finding='Matched controls complete. Ten new matrix pairs evaluated separately.')
    for seed in SEEDS[2:]:
        for case in ('signed','IQ','row_null'):
            for b in (1,3):
                r=test(seed,b,case,'coded',True,1.3,True)
                r['panel']='holdout'; rows.append(r)
        # Corrected flat phase uses almost identical pump expenditure; width and cap identical.
        r=test(seed,3,'IQ','flat',True,1.3,True)
        r['panel']='holdout'; rows.append(r)
        r=test(seed,3,'IQ','coded',False,1.3,True)
        r['panel']='holdout'; rows.append(r)
        if seed%3==0:
            save(rows,summary=summary(rows),finding='Independent loaded tests in progress.')
    for seed in SEEDS[2:6]:
        for stop,phase in [(25.,.01),(60.,.12)]:
            r=test(seed,3,'IQ','coded',True,1.3,True,stop=stop,phase_sigma=phase)
            r['panel']='stress stop %g dB phase %.2f rad'%(stop,phase)
            rows.append(r)
    for m,steps in [(256,24),(512,48),(1024,72)]:
        r=test(SEEDS[2],3,'IQ','coded',True,1.3,True,m=m,steps=steps,noise=False,phase_sigma=0.)
        r['panel']='deterministic grid convergence'; rows.append(r)
    for seed in SEEDS[2:8]:
        for mode in ('periodic','cold'):
            r=test(seed,3,'IQ','coded',True,1.3,True,filter_impl=mode)
            r['panel']='64-arm intermediate filter '+mode
            rows.append(r)
    SETTINGS['causal_filter_stress']='Replace ONLY the intermediate selector by a 64-arm equal-weight delay/star analyzer and reciprocal synthesizer with 0.625 ps delay increments. Pass ports 0..15 with the phase code, attenuate 48 unused ports by stated stop. The free spectral range is 1.60 THz. Each channel has a squared Dirichlet response up to a common 39.375 ps latency. Physical FIR duration 78.75 ps. One test sends an isolated 40 ps field with dark edges and feeds only the latency-aligned central 40 ps into the second guide. The other artificially repeats the input in time and isolates the effect of FSR aliases. Same energy ledger, no added component loss beyond 0.5 dB assumed for mask. Cold case needs no prefix; the periodic test is a diagnostic, and its performance does not price generating prefills. Hypothetical 2x64 delay arms, reciprocal star couplers and 16 phase paths per branch. Output mask and amplifier still use ideal finite-period mode selection. This is a stress on one implementation, not a universal bound.'
    # Reproduce small-signal analytic inversion versus the archive's independent RK4 solver.
    rng=np.random.default_rng(21); m=256
    ps=(rng.normal(size=(3,m))+1j*rng.normal(size=(3,m)))*.15
    sim=R6.serial_propagate(ps,.24,np.full(ps.shape,1.e-7+0j),1.,steps=80)/1.e-7
    SETTINGS['weak_response_relative_check']=NORM(sim-weak(ps,.24))/NORM(sim)
    for seed in SEEDS[:2]:
        for b in (1,3):
            for left,right in zip(operands(seed,b,'signed'),R6.old.operands(seed,N,b,'signed')):
                np.testing.assert_array_equal(left,right)
    report=summary(rows)
    finding='Nine parallel pairs with a fixed binary phase on the intermediate comb reduced the pump-norm requirement relative to a flat selector. Two loaded nonlinear visits per branch require correcting both amplitude and Kerr phase of the delivered pump. Dark-start delay-mask and periodic-mask trials isolate the effects of finite filter filling and free spectral range. The dark-start failure changes the conclusion for isolated packets.'
    save(rows,summary=report,finding=finding)
    print(json.dumps([r for r in report if r['panel']=='holdout'],indent=1),flush=True)

if __name__=='__main__':
    optical_pilot(pilot())
    main_panel()
