"""Kerr-compensated mirrored pumps and a common-carrier temporal DFT output.
Run: OPENBLAS_NUM_THREADS=1 /home/cadmium/miniconda3/envs/decoherence/bin/python -B probe.py
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = HERE / 'measurements.json'
SEED = 26112605
T = 40.0
PITCH = 25.0
BRIGHT = 60_000
HP = 6.62607015e-34 * 299792458 / 1550e-9 * 1e12
HS = HP * 1550 / 1540
TI, TC, TM = .8, .8, .90
ETA_P, ETA_A, ETA_S = .25, .121, .4
KAPPA = np.pi / 2
TARGET_PEAK = .94
CAPS = [64, 128, 256, 516]


def normerr(y, t):
    return float(np.linalg.norm(y-t)/max(np.linalg.norm(t), 1e-30))


def spectrum(x):
    return np.fft.fft(x, axis=-1, norm='forward')


def wave(x):
    return np.fft.ifft(x, axis=-1, norm='forward')


def modes(n):
    return np.arange(n)-n//2


def launch(vals, j, m):
    f = np.zeros((*vals.shape[:-1], m), dtype=complex)
    f[..., j % m] = vals
    return wave(f)


def operands(seed, n, b, case):
    rng = np.random.default_rng(np.random.SeedSequence([seed,n]))
    w,v = rng.normal(size=(2,n,n)) / np.sqrt(n)
    if case == 'archive':
        w,v = np.random.default_rng(np.random.SeedSequence([261126,n])).normal(size=(2,n,n))
        w /= np.linalg.norm(w,axis=1)[:,None]
        v /= np.linalg.norm(v,axis=1)[:,None]
    x = rng.uniform(-np.sqrt(3),np.sqrt(3),(b,n))
    if case in ('iq','null','crest','archive'):
        x = (x+1j*rng.uniform(-np.sqrt(3),np.sqrt(3),(b,n)))/np.sqrt(2)
    if case=='null':
        x -= (x@w[0])[:,None]*w[0]/(w[0]@w[0])
    if case=='crest':
        x[0] = np.sign(w[0]) * (1+1j)/np.sqrt(2)
    return w,v,x


def weak(p,q,lam):
    """Exact small-signal idler/signal in the dispersionless four-mode model."""
    u,v = abs(p)**2, abs(q)**2
    # p q* rotates as exp(+i*lam*kappa*(u-v)*z/2).
    delta = lam*KAPPA*(u-v)/2
    g = np.sqrt(KAPPA**2*u*v + (delta/2)**2)
    return -1j*KAPPA*p*q.conj()*np.sinc(g/np.pi)*np.exp(-1j*lam*KAPPA*(u+v)+.5j*delta)


def programs(w, m, h, method, design_kerr, completion):
    n = len(w)
    j = modes(n)
    z = launch(w,-j,m)
    if completion:
        # Only unobserved Fourier coefficients may change. Reduce the row-kernel crest
        # before the bounded sine conversion; the exact native coefficients stay fixed.
        radius=completion*np.linalg.norm(w,axis=1)[:,None]
        guard=abs(np.fft.fftfreq(m)*m)<=n
        for _ in range(36):
            clipped=z*np.minimum(1.,radius/np.maximum(abs(z),1e-20))
            f=spectrum(clipped)
            f[:,~guard]=0
            f[:,(-j)%m]=w
            z=wave(f)
    scale = TARGET_PEAK/np.maximum(np.max(abs(z),axis=-1),1e-20)
    t = 2*np.pi*np.arange(m)/m
    d = np.zeros(n,dtype=int)
    if method=='raw':
        p = z/np.maximum(np.linalg.norm(w,axis=1),1e-20)[:,None]*np.sqrt(.70)
        q = np.full_like(p,np.sqrt(.70))
        return p,q,d,0.,n
    a = np.arcsin(np.minimum(1.,abs(z)*scale[:,None]))
    # -i is absorbed in the fixed row phase trim.  q = exp(i*d*t) conj(p).
    arg = np.angle(z)
    if method=='continuous':
        ext = np.unwrap(np.column_stack((arg,arg[:,0])),axis=-1)
        winding = np.rint((ext[:,-1]-ext[:,0])/(2*np.pi)).astype(int)
        d = winding % 2
        arg = ext[:,:-1]
    elif method!='principal':
        raise ValueError(method)
    p0 = np.sqrt(a/KAPPA)*np.exp(.5j*(arg + 2*design_kerr*a + d[:,None]*t))
    f = spectrum(p0)
    f[:,abs(np.fft.fftfreq(m)*m)>h] = 0
    p = wave(f)
    q = np.exp(1j*d[:,None]*t)*p.conj()
    return p,q,d,float(np.sum(abs(p-p0)**2)/np.sum(abs(p0)**2)),2*h+1


def rhs(y, lam):
    s,i,p,q = y
    rate = np.stack((p.conj()*q*i,p*q.conj()*s,s.conj()*q*i,s*p*i.conj()))
    u = abs(y)**2
    return -1j*KAPPA*(rate + lam*(u.sum(axis=0)-.5*u)*y)


def propagate(state, lam, steps):
    dz=1/steps
    for _ in range(steps):
        a=rhs(state,lam)
        b=rhs(state+.5*dz*a,lam)
        c=rhs(state+.5*dz*b,lam)
        d=rhs(state+dz*c,lam)
        state += (dz/6)*(a+2*b+2*c+d)
    return state


def field(y,t):
    g=np.vdot(t,y)/max(np.vdot(t,t).real,1e-28)
    return dict(rms=normerr(y,t),i_abs_rms=float(np.sqrt(np.mean((y-t).real**2))),
                q_abs_rms=float(np.sqrt(np.mean((y-t).imag**2))),
                gain_re=float(g.real),gain_im=float(g.imag),projected_gain_db=float(20*np.log10(max(abs(g),1e-20))),
                actual_power_over_target_db=float(20*np.log10(max(np.linalg.norm(y),1e-25)/max(np.linalg.norm(t),1e-25))))


def stage(w, x, *, h, method, design_kerr, lam, energy, steps, bins, tau, limit, noise, rng, arm_delay_ps, completion):
    n,m=len(w),x.shape[-1]
    b=len(x)
    j=modes(n)
    p,q,d,trunc,pwidth=programs(w,m,h,method,design_kerr,completion)
    # Row calibration knows the nominal model and W only. No refit on a drifted guide or test X.
    wk=spectrum(weak(p,q,design_kerr))[:,(-j)%m]
    beta=np.sum(w*wk,axis=1)/np.maximum(np.sum(w*w,axis=1),1e-30)
    # Zero rows are shuttered. Sinc equalizer corrects the output DFT sample-and-hold roll-off.
    sinc=np.sinc(j/bins)
    required=np.where(np.linalg.norm(w,axis=1)>0,1/np.maximum(abs(beta)*sinc,1e-20)**2,0.)
    split=required/max(np.sum(required),1e-30)
    cap_eff=T/(T+tau)
    rel_eff=(T/bins)/(T/bins+tau)
    mux=TM*rel_eff
    target_gain=np.sum(required)/(TI*TC*cap_eff*mux)
    gain=min(max(1.,target_gain),10**(limit/10))
    atten=min(1.,np.sqrt(target_gain))  # uniform trim handles targets requiring net attenuation
    phase=np.exp(-1j*np.angle(beta))*atten
    if arm_delay_ps:
        q=wave(spectrum(q)*np.exp(-2j*np.pi*np.fft.fftfreq(m)*m*arm_delay_ps/T))
    photons=energy/(2*HP)
    state=np.zeros((4,n,b,m),complex)
    state[0]=np.sqrt(TI*split[:,None,None]*BRIGHT/photons)*x
    state[2]=p[:,None,:]
    state[3]=q[:,None,:]
    before=np.mean(abs(state)**2,axis=-1)
    state=propagate(state,lam,steps)
    after=np.mean(abs(state)**2,axis=-1)
    mr=max(float(np.max(abs((after[a]+after[c])-(before[a]+before[c]))/
                        np.maximum(before[a]+before[c],1e-20))) for a,c in [(0,1),(2,1),(2,3)])
    picked=np.mean(state[1],axis=-1)
    pre=picked.T*np.sqrt(TC*cap_eff*photons/BRIGHT)*phase
    var=1.58*(gain-1)/BRIGHT
    out=pre*np.sqrt(gain)
    if noise:
        out += np.sqrt(var/2)*(rng.normal(size=out.shape)+1j*rng.normal(size=out.shape))
    # DFT outputs are one unitary combination per bin; short pulse release supplies sqrt(bins).
    # Midpoints of equally spaced quadrature samples; small phase offset exactly compensates sampling convention.
    pad=np.zeros((b,bins),complex)
    grid_per_bin=m//bins
    pad[:,j%bins]=out*np.exp(2j*np.pi*j*((grid_per_bin-1)/(2*m)))
    signal=np.repeat(wave(pad)*np.sqrt(mux),grid_per_bin,axis=-1)
    # Count actual frequency addresses from each pump support; Q is a mirrored shift of P.
    prog_set=set(); raw_union=set(); useful_paths=0; max_raw=0
    for parity in d:
        idx=-j if method=='raw' else np.arange(-h,h+1)
        iq=np.array([0]) if method=='raw' else int(parity)-idx
        prog_set.update(idx.tolist()+iq.tolist())
        diff=idx[:,None]-iq[None,:]
        raw=np.unique(j[:,None]+np.unique(diff)[None,:])
        raw_union.update(raw.tolist())
        max_raw=max(max_raw,len(raw))
        useful_paths+=int(np.isin(diff,-j).sum())
    span=(max(prog_set)-min(prog_set))*PITCH/1000
    walls=dict(program_P=float(np.mean(abs(p)**2,axis=-1).sum()*energy*.5*b/ETA_P),
               program_Q=float(np.mean(abs(q)**2,axis=-1).sum()*energy*.5*b/ETA_P),
               amp_signal_and_inband_ASE=float((np.sum(abs(pre)**2)*(gain-1)+n*b*var)*BRIGHT*HS/ETA_A),
               incoming_weight_settings=n*n*b*.001,
               emitted_shaper_settings=n*(pwidth+(1 if method=='raw' else pwidth))*b*.002)
    metrics=dict(wall_pj=walls,fresh_fj_mac=sum(walls.values())*1000/(n*n*b),
                 gain_required_db=float(10*np.log10(max(target_gain,1e-20))),gain_applied_db=float(10*np.log10(gain)),
                 gain_capped=bool(target_gain>gain*(1+1e-10)),ASE_rms_per_selected_mode=float(np.sqrt(var)),
                 per_pump_delivered_pj_per_row_mean=walls['program_P']*ETA_P/(b*n),
                 capture_eff=cap_eff,release_eff=rel_eff,DFT_route_tx=TM,
                 pump_truncated_power_fraction=trunc,rows_with_odd_winding=int(d.sum()),
                 weak_native_operator_rms_after_row_trim=normerr(wk/np.where(abs(beta)>1e-20,beta,1)[:,None],w),
                 max_manley_rowe_residual=mr,peak_fractional_pump_depletion=float(np.max((before[2]-after[2])/np.maximum(before[2],1e-20))),
                 emitted_idler_photons=float(np.sum(after[1])*photons),captured_mode_photons_before_loss=float(np.sum(abs(picked)**2)*photons),
                 output_photons=float(np.sum(np.mean(abs(signal)**2,axis=-1))*BRIGHT),
                 input_photons=float(np.sum(np.mean(abs(x)**2,axis=-1))*BRIGHT),
                 unique_source_teeth=len(prog_set),source_span_thz=span,source_cap_pass=[c for c in CAPS if len(prog_set)<=c and span<=6.5],
                 first_order_raw_idler_teeth_per_guide=max_raw,first_order_raw_idler_union=len(raw_union),
                 first_order_raw_idler_union_span_thz=(max(raw_union)-min(raw_union))*PITCH/1000,
                 input_native_first_order_frequency_paths=n*b*n*pwidth*(1 if method=='raw' else pwidth),
                 first_order_paths_landing_on_all_selected_modes=b*useful_paths,
                 high_grid_edge_energy_fraction=float(np.max(np.sum(abs(spectrum(state)[...,abs(np.fft.fftfreq(m))>.45])**2,axis=-1)/np.maximum(after,1e-20))))
    return signal,metrics


def trial(seed=SEED,n=16,b=1,case='signed',method='continuous',h=24,design_kerr=1.,lam=1.,
          energy=1.,steps=28,bins=128,m=512,tau=.1,limit=24.,noise=False,arm_delay_ps=0.,completion=0.):
    opts=dict(h=h,method=method,design_kerr=design_kerr,lam=lam,energy=energy,steps=steps,
              bins=bins,tau=tau,limit=limit,noise=noise,arm_delay_ps=arm_delay_ps,completion=completion)
    assert m%bins==0 and 2*h+3<m
    w,v,x=operands(seed,n,b,case)
    j=modes(n)
    target=x@w.T
    target2=target@v.T
    rng=np.random.default_rng(np.random.SeedSequence([seed,234,b]))
    first,a=stage(w,launch(x,j,m),rng=rng,**opts)
    second,c=stage(v,first,rng=rng,**opts)
    y=spectrum(first)[:,j%m]; z=spectrum(second)[:,j%m]
    return dict(family='single-pass mirrored BS pumps' if method!='raw' else 'uniform BS with raw pump and mono reference',
                seed=seed,R=n,K=n,B=b,case=case,settings=opts,grid_samples=m,useful_real_macs_per_layer=n*n*b,
                two_layer_useful_real_macs=2*n*n*b,fresh_weight_values_per_layer=n*n,
                charged_fresh_weight_values_per_layer=n*n*b,native_outputs_per_layer=n*b,
                visits_per_layer=n*b,useful_MACs_per_visit=n,installed_nonlinear_guides_per_layer=n,
                useful_MAC_per_second_per_installed_guide_at_1Gvector_s=n*1e9,
                temporal_DFT_ports=bins,installed_2x2_butterflies_per_layer=bins*(bins.bit_length()-1)//2,
                first=a,second=c,first_native=field(y,target),cascade_native=field(z,target2),
                first_full_packet=field(first,launch(target,j,m)),cascade_full_packet=field(second,launch(target2,j,m)),
                first_outside_native_power_fraction=float(1-np.sum(abs(y)**2)/np.sum(np.mean(abs(first)**2,axis=-1))),
                near_null_first_row_abs_error=float(np.max(abs(y[:,0]-target[:,0]))) if case=='null' else None,
                cascade_partial_fresh_fj_mac=(a['fresh_fj_mac']+c['fresh_fj_mac'])/2,
                external_input_wall_pj_if_generated=float(np.sum(abs(x)**2)*BRIGHT*HS/ETA_S))


def controls():
    d=json.loads((ROOT/'results/native-width-comparison/round-001/scaling.json').read_text())
    rows=[]
    for x in d['widths']:
        n=x['width']
        if n not in (8,16,32,128):
            continue
        for family,ledger,res in [('serial repeated-Hankel FWM',x['serial_fwm_balanced'],x['serial_fwm_balanced']['resources']),
                                  ('grouped circular SFG',x['sfg_grouped']['1'],x['sfg_grouped_resources'])]:
            for b in (1,3):
                rows.append(dict(family=family,R=n,K=n,B=b,pitch_ghz=PITCH,useful_real_macs_per_layer=n*n*b,
                                 scope='archived balanced/mean pump and amplifier estimate; nominal unity; no end-to-end cascade precision claim',
                                 visits_per_layer=res['total_guide_visits']*b,archived_cost_fj_mac=ledger['electrical_fj_mac'],
                                 fresh_wall_pj_for_B=ledger['electrical_pj_vector']*b,ledger=ledger,resources=res))
    for x in d['matched_supplied_dense_fwm']['matrices']:
        rows.append(dict(family='serial repeated-Hankel same supplied W, width 8',R=8,K=8,B=1,pitch_ghz=PITCH,
                         useful_real_macs_per_layer=64,archived_cost_fj_mac=x['fwm_electrical_fj_mac'],ledger=x))
    return rows


SETTINGS=dict(seed=SEED,period_ps=T,pitch_GHz=PITCH,brightness_photons_per_unit=BRIGHT,vector_rate_Hz=1e9,
              optical_photon_pj=dict(data=HS,pump=HP),power_transmission=dict(input=TI,capture_path=TC,output_mesh=TM),
              wall_efficiency=dict(pumps=ETA_P,amplifier=ETA_A,data=ETA_S),target_peak=TARGET_PEAK,
              cap_teeth=CAPS,primary_max_program_span_THz=6.5,noise_spontaneous_factor=1.58,
              controls_source='results/native-width-comparison/round-001/scaling.json',
              parent=['archive/2026-11-25-mvm/notes/scattering_multipliers.md','agent-rounds/round-0002/measurements.json',
                      'agent-rounds/round-0004/probe.py and measurements.json'],
              evidence='Conditional classical four-envelope propagation, fixed-pump analytic small-signal compiler, finite rectangular packet, ideal equal velocities and mode-selective paths. No built device.',
              construction='At 25 GHz pitch all rows collect the same 1540 nm center in an idler spatial mode. Both 1550 nm pumps are independently shaped spatial modes around the same center. Common carrier allows a fixed spatial FFT mesh to synthesize output time slots. No data measurement or electrical rewrite.',
              compiler='For row w, h(t)=sum_k w_k exp(-ij_k Omega t). a=asin(.94 |h|/max|h|). Set p=sqrt(a/(pi/2)) exp(i[unwrap(arg h)+2 lambda a+d Omega t]/2), q=exp(id Omega t) conjugate(p). d=winding mod 2 closes the square root on the source grid. Truncate p to [-H,H], synthesize the exact mirrored q. Equal instantaneous pump powers eliminate differential detuning. In the undepleted equal-pump model, the full Kerr phase is -2 lambda a. Gain, split and phase use W alone. Fresh inputs W are arbitrary iid signed Gaussian entries of variance 1/N, without enforced row norms, except the same-matrix archival control.',
              dynamics='Use RK4 for full resonant exchange plus SPM=.5 lambda and XPM=lambda relative to exchange. The pi/2 scale energy is TOTAL delivered pJ for two equal unit CW envelopes during 40 ps; all pumps freshly emitted on every visit. External coherent input is supplied. Photons and conservation are photon-flux normalized. A fixed phase-insensitive gain bank restores selected complex row fields, limited per row. ASE is independent circular complex Gaussian in stored row modes. Pump noise, squeezing and all-mode spontaneous conversion omitted.',
              finite_output='Each of R rows captures the complete idler against a flat 40 ps mode, dumping the residual. A memory with coupling rate 1/(t+tau) captures uniformly with power efficiency T/(T+tau). Time-reversed release on a T/L window makes a flat short packet with efficiency (T/L)/(T/L+tau). Amplify each captured mode before release. Zero-pad row ports into a fixed L-point unitary optical FFT; L delayed ports feed a lossless scheduled serializer. This produces staircase approximations to native Fourier modes. Feed the entire emitted waveform, including coherent images and sampled ASE, directly into the second independent W. Native and absolute full-packet errors reported separately. Flat mode shuttering, exact clock, mesh phases, and common carrier are conditional.',
              schedule='One 40 ps capture and one 40 ps emission train per layer within a 1 ns frame. Independent columns serialized for B frames and every W re-launched; no optical storage/reuse credit. At 1 Gvector/s per layer: R compute guides, two shaper ports/guide, R memories, R gain and complex trim channels, W-dependent 1:R variable splitter, L-port fixed FFT (radix-2 butterfly count in rows), L delays and an L:1 switched serializer. Double banks for two layers. Quoted throughput conditional on loading, switching, and reset.',
              budget='Pump delivery plus in-band signal and ASE restoration plus 1 fJ per incoming real coefficient and 2 fJ per addressed complex shaper tooth per pulse. Pump branches priced independently, even mirrored replay. During one B-vector multiplication W contains R*K numbers but its physical program is reissued B times. Incoming W bit rate at 8 bits is 8*R*K*1e9 bits/s for fresh B=1. External input generation optional; final optical output delivered, no detector/LO. No input quantization is implied by the example bit rate.',
              spectral='Source caps apply to discrete carrier centers. A single finite rectangular pulse has sinc skirts. Unused raw idlers dumped; first-order multiplicities on a native input count k,p,q triplets; cascade images add other frequencies. Report guard-edge power and convergence for higher-order mixing; no assertion of hard band limitation. Second pump uses reflected tooth addresses with shift parity 0 or 1.',
              omissions='Incoming weight transport, compiler cost, pump shaping/excess loss beyond lumped transmission and assumed setting energy, phase locks, memory/serializer drive and timing, DFT mesh stabilization and area, amplifier bias/saturation/wideband ASE, intermodal dispersion and unwanted mode families. No wall-plug total or guaranteed achievable switching time.',
              uncertainty='Sample panel and sensitivities are conditional model variation. Optical nonlinearity, mode overlap, shaper bandwidth, gain and sub-ps memory coupling await measurements.')


def save(rows):
    panel=[]
    for b in (1,3):
        group=[r for r in rows if r.get('panel') and r['B']==b]
        if group:
            panel.append(dict(B=b,count=len(group),native_cascade_rms_min_median_max=np.quantile([r['cascade_native']['rms'] for r in group],[0,.5,1]).tolist(),
                              full_cascade_rms_min_median_max=np.quantile([r['cascade_full_packet']['rms'] for r in group],[0,.5,1]).tolist(),
                              mean_partial_fresh_fj_mac=float(np.mean([r['cascade_partial_fresh_fj_mac'] for r in group]))))
    finding = "Two equal-power mirrored pumps compensate scalar pump Kerr in the small-signal model. Finite drive bandwidth, signal backaction and reconstruction images limit the loaded cascade."
    for item in panel:
        group=[r for r in rows if r.get('panel') and r['B']==item['B']]
        item['full_cascade_pass_count_at_10pct']=sum(r['cascade_full_packet']['rms']<=.1 for r in group)
    OUT.write_text(json.dumps(dict(settings=SETTINGS,seed=SEED,rows=rows,panel=panel,finding=finding),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    rows=[]
    for mode in ('raw','principal','continuous'):
        r=trial(method=mode,case='iq')
        rows.append(r)
        save(rows)
        print(mode,round(r['cascade_native']['rms'],4),round(r['cascade_full_packet']['rms'],4),round(r['cascade_partial_fresh_fj_mac'],2),flush=True)
    rows.extend(controls())
    save(rows)
    opt=dict(h=31,completion=1.25,energy=2.,bins=128,m=1024,tau=.1,limit=20.,steps=32)
    for change in [dict(method='raw',completion=0.),dict(method='principal',completion=0.),
                   dict(completion=0.),dict(method='principal'),{},dict(design_kerr=0.),
                   dict(lam=.8),dict(lam=1.2),dict(arm_delay_ps=.25),dict(arm_delay_ps=1.),
                   dict(tau=.5),dict(bins=64),dict(h=8),dict(h=15),dict(energy=.3),
                   dict(energy=8.19),dict(m=2048,steps=64)]:
        row=trial(case='iq',**(opt|change))
        row['comparison']='matched single-variable or named ablation'
        rows.append(row)
        save(rows)
    for seed in range(SEED,SEED+8):
        for b in (1,3):
            row=trial(seed=seed,b=b,case='signed',noise=True,**opt)
            row['panel']=True
            rows.append(row)
        save(rows)
    for case in ('null','crest','iq'):
        for noise in (False,True):
            rows.append(trial(case=case,b=3,noise=noise,**opt))
    rows.append(trial(n=8,seed=261126,case='archive',b=3,noise=True,**opt))
    rows.append(trial(n=32,case='iq',b=1,noise=True,**(opt|dict(h=63,bins=256))))
    save(rows)
    print(json.dumps(json.loads(OUT.read_text())['panel']),flush=True)

    # Reprice the hybrid with the same CW-derived isolated-pair conversion as the serial benchmark.
    matched_energy=4.*KAPPA/np.arcsin(np.sqrt(.468))
    for b in (1,3):
        r=trial(case='signed',b=b,noise=True,**(opt|dict(energy=matched_energy)))
        r['comparison']='same isolated-pair coefficient as archived 50 mW + 50 mW serial extrapolation'
        rows.append(r)
    # Finite native-width stress; the same gain ceiling and finite source span are enforced.
    rows.append(trial(n=128,noise=True,**(opt|dict(h=95,m=2048,bins=512))))
    save(rows)

    import sys
    sys.path.insert(0,str(ROOT/'models'))
    from repeated_hankel_screen import _fit_supplied, ETA
    from mvm_scaling_comparison import _fwm_controls
    w,v,_=operands(SEED,16,1,'signed')
    factors=[_fit_supplied(mat,SEED+i) for i,mat in enumerate((w,v))]
    for b in (1,3):
        w,v,x=operands(SEED,16,b,'signed')
        s=x.astype(complex)
        rng=np.random.default_rng(np.random.SeedSequence([SEED,234,b]))
        stage_rows=[]
        for taps,fit in factors:
            costs=dict(pump=0.,signal_gain_and_ASE=0.,incoming_weights=.001*16*16*b,real_factor_settings=.001*taps.size*b)
            peak_sv=0.
            peak_g=0.
            for step,prog in enumerate(taps):
                A=prog[np.add.outer(np.arange(16),np.arange(16))]
                amp=np.sqrt(ETA)/np.linalg.norm(prog)
                peak_sv=max(peak_sv,float(np.linalg.norm(amp*A,2)))
                amp*=10**(-.4/20) if step<len(taps)-1 else 1
                G=min(1/amp**2,100.)
                peak_g=max(peak_g,G)
                sig=amp*(s.conj()@A.T)
                var=1.58*(G-1)/BRIGHT
                costs['pump']+=b*_fwm_controls(PITCH)['both_pump_rails_wall_pj_per_visit']
                costs['signal_gain_and_ASE']+=float(((G-1)*np.sum(abs(sig)**2)+var*sig.size)*BRIGHT*HS/ETA_A)
                s=np.sqrt(G)*sig+np.sqrt(var/2)*(rng.normal(size=s.shape)+1j*rng.normal(size=s.shape))
            stage_rows.append(dict(wall_pj=costs,fit=fit,max_pre_gain_singular_value=peak_sv,peak_gain_db=float(10*np.log10(peak_g))))
        rows.append(dict(family='serial repeated Hankel fit to same width-16 signed W,V and X',
                         scope='Conditional weak selected-band conjugating factor transfer; independent amplifier ASE at each visit. Gain capped at 20 dB. Actual pumps, unwanted modes, depletion, pump noise and amplifier compression unmodeled. A singular value above 1 also violates a passive photon-conversion interpretation.',
                         seed=SEED,R=16,K=16,B=b,pitch_ghz=PITCH,useful_real_macs_per_layer=256*b,
                         visits_per_layer=len(taps)*b,pump_teeth=31,stages=stage_rows,cascade_native=field(s,x@w.T@v.T),
                         cascade_partial_fresh_fj_mac=1000*sum(sum(a['wall_pj'].values()) for a in stage_rows)/(2*256*b)))
    # Independent low-signal test of the compiler against integration, including unequal pumps.
    p=np.array([.8+.3j,.3-.5j,1.2-.1j])
    q=np.array([.5-.8j,.6+.4j,.2+.7j])
    tiny=np.array([1+2j,-2+1j,.7j])*1.e-7
    state=np.stack((tiny,np.zeros_like(tiny),p,q))
    err=normerr(propagate(state,1.,160)[1]/tiny,weak(p,q,1.))
    assert err<1e-7
    SETTINGS.update(analytic_weak_transfer_test_max_relative_l2=err,
                    matched_pi2_total_pj=matched_energy,
                    source_strength='At .468 isolated-pair conversion for 50 mW on each pump for 40 ps, total pi/2 energy = 4 pJ times (pi/2)/asin(sqrt(.468)). Primary 2 pJ is an optimistic coefficient, distinct from this common-anchor stress.',
                    completion='36 alternating time-domain crest clips to 1.25 times row L2 norm and projections restoring every native Fourier coefficient; only guard coefficients up to |j|=N may vary. The largest resulting crest determines the actual programmed scale. No input or target outputs used.',
                    delay_test='Spectral linear phase on Q inside a common rectangular carving gate; equivalent periodic intra-packet skew, without common gate edge displacement.',
                    time_grid='Exact zero-order-hold serializer with midpoint phase for discrete sampling. sinc(j/L) is the continuous limit. Grid and longitudinal refinement tested.',
                    missing_rail_sensitivity='At N=16 and 1 Gvector/s each additional 1 mW per installed layer adds 3.90625 fJ/useful MAC.')
    save(rows)
