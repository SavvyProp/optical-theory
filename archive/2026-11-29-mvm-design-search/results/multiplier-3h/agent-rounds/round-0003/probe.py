"""Reciprocal simultaneous row-block reads, resolved by three frequency classes.

Run OPENBLAS_NUM_THREADS=1 /home/cadmium/miniconda3/envs/decoherence/bin/python -B probe.py.
All frequencies are offsets. Time is in native comb periods. Fourier coefficients
represent packet-integrated photon amplitudes except for dimensionless pump drive.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import ellipj

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SEED = 26112633
PITCH = 25.
PHOTONS = 60000
HC = 6.62607015e-34 * 299792458
EP = HC / 860e-9 * 1e12
ES = HC / 1540e-9 * 1e12
EI = EP + ES
KAPPA = .008
TI, TO = .8, .8
A = .30
FULL_SCALE = 4.
LO = 20000
CAPS = (64, 128, 256, 516)
OUT = HERE / 'measurements.json'


def rel(y,t):
    return float(np.linalg.norm(y-t)/max(np.linalg.norm(t), 1e-20))


def metrics(y,t):
    gain = np.vdot(t,y) / max(np.vdot(t,t).real, 1e-20)
    return dict(relative_complex_rms=rel(y,t), absolute_complex_rms=float(np.sqrt(np.mean(abs(y-t)**2))),
                i_error=float(np.sqrt(np.mean((y-t).real**2))),
                q_error=float(np.sqrt(np.mean((y-t).imag**2))),
                projected_gain=[float(gain.real), float(gain.imag)],
                loaded_power_ratio_db=float(20*np.log10(max(np.linalg.norm(y),1e-20)/np.linalg.norm(t))))


def jobs(r,b,m,duplex):
    # Each tuple identifies a column and a disjoint set of output rows.
    blocks = [(c, np.arange(i,min(i+m,r))) for i in range(0,r,m) for c in range(b)]
    lanes = 2 if duplex else 1
    return [blocks[i:i+lanes] for i in range(0,len(blocks),lanes)]


def response(p,s,signal_scale):
    # dP/dz=-conj(S)*I, dS/dz=-conj(P)*I, dI/dz=P*S, zero incident I.
    # I=min(|P|,|S|)*sn(max(|P|,|S|) z | min^2/max^2) with product phase.
    hi=np.maximum(abs(p),abs(s)*signal_scale)
    lo=np.minimum(abs(p),abs(s)*signal_scale)
    ratio=lo/np.maximum(hi,1e-100)
    sn=ellipj(hi, np.minimum(1.,ratio**2))[0]
    return p*s*sn/np.maximum(hi,1e-100)


def layer(w,x,version,reflection,rng,noise=False,oversample=10,gate=1.,phases=(.3,-.6,.4),
          kappa=KAPPA, amplitude=A, scale=FULL_SCALE, oeo=True, photons=PHOTONS):
    r,k=w.shape[-2:]
    b=x.shape[1]
    m=2
    groups=(r+m-1)//m
    duplex=version in ('ordinary','tagged')
    period=3 if version in ('separate_long','tagged') else 1
    # The same photons per coordinate are distributed over period*T and groups.
    coeff=np.sqrt(kappa*EP*photons*TI/(groups*period))
    detected=photons*TI*TO/groups*amplitude**2
    clock=np.arange(oversample*period*(3*k))/ (oversample*period*(3*k))
    freq=period*np.arange(k)
    errfactor=reflection*np.exp(1j*np.asarray(phases))
    out=np.zeros((r,b),complex)
    raw=0.
    selected=0.
    mincal=1.
    optpump=0.
    pump_peak=0.
    noise_var_sum=0.
    for pair in jobs(r,b,m,duplex):
        data=[]
        pump=[]
        sel=[]
        cals=[]
        for d,(col,rows) in enumerate(pair):
            off=d if version=='tagged' else 0
            matrix=w if w.ndim==2 else w[col]
            q=np.zeros(len(clock),complex)
            q[off+period*np.arange(len(rows)*k)]=(amplitude*matrix[rows,::-1]).ravel()
            p=np.fft.ifft(q,norm='forward')
            e=float(np.vdot(q,q).real*period/kappa)
            optpump+=e
            pump_peak=max(pump_peak,e)
            f=np.zeros_like(q)
            f[off+freq]=x[:,col]
            data.append(np.fft.ifft(f,norm='forward'))
            pump.append(p)
            sel.append(2*off+period*((np.arange(len(rows))+1)*k-1))
            # Factory W-dependent scalar, using the no-reflection undepleted
            # full-comb SFG response to every input basis, never held-out X.
            h=np.fft.fft(p*np.sinc(abs(p)/np.pi),norm='forward')
            mat=h[sel[-1][:,None]-(off+freq)[None,:]]/amplitude
            power=np.sum(matrix[rows]**2,axis=1)
            cal=np.divide(np.sum(matrix[rows]*mat,axis=1), power,
                          out=np.ones(len(rows),complex),where=power>1e-16)
            cals.append(cal)
            mincal=min(mincal,float(min(abs(cal))))
        twin=len(pair)==2
        emitted=[]
        # Lumped coherent replicas enter the opposite co-propagating triplet
        # at its input. The idler leakage path is separately summed at output.
        for d in range(len(pair)):
            p=pump[d]+(errfactor[0]*pump[1-d] if twin else 0)
            s=data[d]+(errfactor[1]*data[1-d] if twin else 0)
            emitted.append(response(p,s,coeff))
        for d,(col,rows) in enumerate(pair):
            v=emitted[d]+(errfactor[2]*emitted[1-d] if twin else 0)
            used=round(gate*len(clock))
            vhat=np.fft.fft(v[:used],n=len(clock),norm='forward')/gate
            stream=vhat[sel[d]]/amplitude/cals[d]
            raw+=float(np.mean(abs(emitted[d])**2))
            selected+=float(np.sum(abs(np.fft.fft(emitted[d],norm='forward')[sel[d]])**2))
            # Heterodyne complex vacuum variance 1 photon. LO correction uses
            # actual mode brightness, plus two reset nodes per quadrature.
            var=(1+detected*abs(stream*cals[d])**2/LO+200/LO)/(detected*abs(cals[d])**2*gate)
            noise_var_sum+=float(np.sum(var))
            if noise:
                stream += np.sqrt(var/2)*(rng.normal(size=len(rows))+1j*rng.normal(size=len(rows)))
            if oeo:
                stream=np.clip(stream.real,-scale,scale)+1j*np.clip(stream.imag,-scale,scale)
            out[rows,col]=stream
    return out,dict(delivered_weight_pj=optpump,peak_weight_pj_per_lane=pump_peak,
                    minimum_calibration_field=mincal,mode_noise_rms=np.sqrt(noise_var_sum/(r*b)),
                    selected_fraction_generated_idler=selected/max(raw,1e-50),
                    detected_photons_per_unit_before_calibration=detected)


def run(n,b,version,db,seed,stress='signed',oversample=10,gate=1.,kappa=KAPPA,phases=(.3,-.6,.4),photons=PHOTONS):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n,b]))
    w1,w2=rng.normal(size=(2,n,n))
    for w in (w1,w2):
        w/=np.linalg.norm(w,axis=1,keepdims=True)
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(n,b)).astype(complex)
    if stress=='archive_pair':
        archived_rng=np.random.default_rng(np.random.SeedSequence([261126,n]))
        w1,w2=archived_rng.normal(size=(2,n,n))
        for w in (w1,w2):
            w/=np.linalg.norm(w,axis=1,keepdims=True)
    if stress=='unequal_norm':
        for w in (w1,w2):
            w*=rng.uniform(.25,1.5,size=(n,1))
    if stress=='crest_null':
        w1[0]=1/np.sqrt(n)
        x[:n//2]=1
        x[n//2:]=-1
    if stress=='complex':
        x=(x+1j*rng.uniform(-np.sqrt(3),np.sqrt(3),(n,b)))/np.sqrt(2)
    if stress=='aligned':
        w1[0]=1/np.sqrt(n)
        x[:,0]=np.sqrt(3)
    if stress=='null':
        # Zero the first row of each target column by orthogonal projection,
        # retain the legal per-tooth launch range.
        x-=w1[0,:,None]*(w1[0]@x)[None,:]
        x*=np.minimum(1.,np.sqrt(3)/np.max(abs(x),axis=0))
    refl=0. if db is None else 10**(-db/20)
    args=dict(version=version,reflection=refl,rng=rng,oversample=oversample,gate=gate,kappa=kappa,phases=phases,photons=photons)
    y,l1=layer(w1,x,**args)
    z,l2=layer(w2,y,**args)
    yn,_=layer(w1,x,**args,noise=True)
    zn,_=layer(w2,yn,**args,noise=True)
    t=w1@x
    u=w2@t
    ledger=resources(n,b,version,l1['delivered_weight_pj'],photons)
    next_ledger=resources(n,b,version,l2['delivered_weight_pj'],photons)
    next_rails=next_ledger['wall_rails_pj_for_B']
    # Stage two receives the existing comb and needs no external operand writer.
    extra=sum(next_rails.values())-next_rails['input_iq_carriers']-2*.060*n*b
    pair_wall=sum(ledger['wall_rails_pj_for_B'].values())+extra
    return dict(cascade_total_wall_pj_for_B=pair_wall,cascade_fj_mac=1000*pair_wall/(2*n*n*b),
                family=version,evidence="conditional depleted flat-QPM simulation plus receiver/writer allocations",
                native_photons_per_unit=photons,samples_per_3K_fine_bins=oversample,
                target_max_abs_quadrature=float(max(np.max(abs(t.real)),np.max(abs(t.imag)))),
                R=n,K=n,B=b,seed=seed,case=stress,
                reflection_power_isolation_db=db,analysis_window_fraction=gate,kappa_per_pj=kappa,
                useful_real_macs=n*n*b,independent_output_coordinates=n*b,
                first=metrics(y,t),cascade=metrics(z,u),first_with_sampled_noise=metrics(yn,t),
                cascade_with_sampled_noise=metrics(zn,u),
                null_first_row_abs_error=float(np.sqrt(np.mean(abs(y[0]-t[0])**2))),
                phase_radians=list(phases),second_delivered_weight_pj=l2['delivered_weight_pj'],
                native_output_signal_pj=float(np.sum(abs(y)**2)*ES*photons),
                **l1,**ledger)


def resources(n,b,version,weight_pj,photons):
    m=2
    g=(n+m-1)//m
    duplex=version in ('ordinary','tagged')
    period=3 if version in ('separate_long','tagged') else 1
    concurrency=2 if duplex else 1
    guides=(g+concurrency-1)//concurrency
    faces=concurrency*guides
    tags=(version=='tagged')
    teeth=m*n
    # Count union of occupied lines, fine-grid slots (includes holes), and raw span.
    span=(teeth-1+tags/3)*PITCH/1000
    union=teeth*(1+int(tags))
    raw=(m+1)*n-1
    slot_count=3*(teeth-1)+2 if tags else teeth
    macs=n*n*b
    events=len(jobs(n,b,m,duplex))
    # Per 1 ns vector frame, all guide faces service one packet (up to 120 ps).
    # One batch of B columns occupies B frames; native columns are deskewed.
    # fJ -> pJ conversion for setting, receiver and driver allowances.
    writer_pj=2*FULL_SCALE**2*photons*ES/.4*n*b
    rails=dict(fresh_shaped_pump=weight_pj/.25,
               input_iq_carriers=writer_pj, output_iq_carriers=writer_pj,
               detected_reference=LO*EI/.25*n*b,
               input_and_output_dual_drive=2*2*.060*n*b,
               dual_balanced_readout=2*.120*n*b,
               cold_weight_settings=.001*macs,
               clock_phase_and_control_allowance=5.*b)
    return dict(incoming_distinct_real_W=n*n,incoming_fresh_real_settings_charged=macs,
                sustained_independent_weight_values_per_s_fresh_each_vector=n*n*1e9,
                input_complex_coordinates=n*b, installed_nonlinear_guides=guides,
                directional_guide_visits=b*g, simultaneous_guide_events=events,
                macs_per_directional_visit=macs/(b*g),macs_per_occupied_guide_event=macs/events,
                conditional_gmac_s_per_installed_guide=n*n/guides,
                source_pump_lines_per_end=teeth,source_pump_occupied_union_lines=union,
                source_union_fine_lattice_slots=slot_count,source_union_span_thz=span,
                occupied_union_passing_caps=[c for c in CAPS if union<=c and span<=6.5],
                filled_lattice_passing_caps=[c for c in CAPS if slot_count<=c and span<=6.5],
                native_input_and_output_span_thz=(n-1)*PITCH/1000,
                first_order_raw_idler_bins_per_direction=raw,
                first_order_raw_idler_union_desired_pairings=(1+int(tags))*raw,
                first_order_raw_idler_union_including_reflections=(3*raw if tags else raw),
                two_layer_useful_real_macs=2*macs,two_layer_directional_visits=2*b*g,
                two_layer_installed_nonlinear_guides=2*guides,
                raw_idler_union_span_thz=(raw-1+2*int(tags)/3)*PITCH/1000,
                intended_frequency_pairs_per_directional_visit=k_pairs(n,m),
                signal_pump_pair_terms_per_matrix_intended=k_pairs(n,m)*b*g,
                selected_complex_modes_per_directional_visit=m,
                native_packet_ps=40,guide_packet_ps=40*period,guide_tick_ps=1000,
                nominal_native_net_field_gain=1,wall_rails_pj_for_B=rails,
                fresh_fj_mac=sum(rails.values())*1000/macs,
                pump_only_fj_mac=rails['fresh_shaped_pump']*1000/macs,
                parts_per_layer=dict(guide_bodies=guides,pump_injection_ports=faces,
                    shaped_pump_banks=faces,weight_controls_at_once=faces*teeth,
                    input_fanout_leaves=g,native_iq_input_modulators=n,native_iq_output_modulators=n,
                    selected_mode_receivers=faces*m,balanced_receiver_pairs_per_mode=2,
                    phase_referenced_lo_distribution=1,output_holds_minimum=n*b,
                    per_end_idler_extractors=faces,comb_mux_demux_native_ports=2,
                    data_row_group_port_routes=g*concurrency if b>1 and duplex else g,
                    bidirectional_end_wavelength_routers=faces if duplex else 0,
                    shared_three_copy_packet_extender=int(period==3),
                    extender_delays_ps=[40,80] if period==3 else [],
                    shifted_data_rails_per_guide=int(tags),shifted_pump_banks_per_guide=int(tags)),
                partial_budget=True)


def k_pairs(n,m):
    return m*n*n


def archive_controls(widths):
    path=ROOT/'results/native-width-comparison/round-001/scaling.json'
    archive=json.loads(path.read_text())
    rows=[]
    for p in archive['widths']:
        n=p['width']
        if n not in widths:
            continue
        for name in ('serial_fwm_balanced','sfg_grouped'):
            item=p[name] if name=='serial_fwm_balanced' else p[name]['1']
            resource=p[name]['resources'] if name=='serial_fwm_balanced' else p[name+'_resources']
            rows.append(dict(family=name,evidence='archived conditional pump + amplifier rails',
                    R=n,K=n,B=1,useful_real_macs=n*n,native_pitch_ghz=25,native_photons_per_unit=60000,
                    partial_fj_mac=item['electrical_fj_mac'],nominal_net_power_gain_db=0,
                    scope=('balanced factors, no arbitrary-matrix gain certificate at this width'
                           if name=='serial_fwm_balanced' else 'weak-conversion grouped circular, 1x slope'),
                    source=str(path.relative_to(ROOT)),**resource))
    a=archive['matched_supplied_dense_fwm']
    for j,mat in enumerate(a['matrices']):
        rows.append(dict(family='serial_fwm_supplied_fitted',R=8,K=8,B=1,useful_real_macs=64,
                         seed=a['seed'],matrix_index=j,native_pitch_ghz=25,**mat,
                         evidence='archived conditional fitted-factor ledger; matched W used in archive_pair'))
    return rows


def check():
    from scipy.integrate import solve_ivp
    err=[]
    for p,s in ((.02,.9),(1.8,.3),(.8,.8),(1.1,4.)):
        def rhs(z,y):
            p,s,i=y
            return -s*i,-p*i,p*s
        ref=solve_ivp(rhs,[0,1],[p,s,0.],rtol=2e-12,atol=1e-13,method='DOP853').y[2,-1]
        err.append(float(abs(response(p,s,1.)-ref)))
    assert max(err)<1e-10
    # Non-square, partial final block; compare both quadratures in weak limit.
    rng=np.random.default_rng(SEED-1)
    w=rng.normal(size=(7,11))/np.sqrt(11)
    x=(rng.normal(size=(11,3))+1j*rng.normal(size=(11,3)))*1e-3
    z,_=layer(w,x,'tagged',0.,rng,amplitude=1e-4,oeo=False)
    alg=rel(z,w@x)
    assert alg<1e-6
    # Strong directional discrimination: independently change BOTH matrices
    # as well as BOTH column fields in one duplex encounter schedule.
    mats=rng.normal(size=(2,32,32))
    mats/=np.linalg.norm(mats,axis=-1,keepdims=True)
    fields=rng.uniform(-np.sqrt(3),np.sqrt(3),(32,2))
    pred,_=layer(mats,fields,'tagged',10**(-24/20),rng)
    truth=np.column_stack([mats[c]@fields[:,c] for c in range(2)])
    independent_errors=[rel(pred[:,c],truth[:,c]) for c in range(2)]
    return dict(two_distinct_W_and_columns_tagged_first_relative_errors=independent_errors,
                two_distinct_W_diagnostic_fresh_weight_values=2048,max_elliptic_vs_three_wave_ode_abs=max(err),rectangular_7x11_B3_complex_weak_rms=alg)


def save(rows,checks):
    settings=dict(seed=SEED,native_pitch_ghz=PITCH,native_photons_per_unit=PHOTONS,
        controls_file='results/native-width-comparison/round-001/scaling.json',
        prior=['archive/2026-11-25-mvm/notes/two_output_mvm.py',
               'design/interleaved-ring.md','semantic/row-packing/proposal-001.json',
               'semantic/row-packing/proposal-003.json','agent-rounds/round-0002/measurements.json',
               'numerical/rows128/trials.jsonl record 91eea9a07d9c1004'],
        component_constants=dict(TI=TI,TO=TO,nominal_kappa_per_pj=KAPPA,weight_field_scale=A,lo_photons_per_complex_mode=LO,
            electronics_variance_electron_squared=200,weight_setting_fj=1,drive_fj_per_quadrature=60,balanced_read_fj=120,common_controls_mw=5),
        prior_feedback='Prior row packing grew column span; mask-stationary storage incurred delay loss. Round 2 saved a full-field DFG result despite timeout. Here directions carry different row groups at B=1 or different columns at B=2, with no resident pump and optional internal offsets.',
        native_vector_rate_hz=1e9,field_full_scale_per_quadrature=FULL_SCALE,
        gain='No fitting to test X. One scalar complex calibration per row, computed from the undepleted full-basis response to the supplied pump. Known pump scale and both calibrated detector voltages drive the full native I/Q writer. Unity target field gain; output range +/-4 on each axis, any legal target beyond that range clips.',
        price='Primary fresh W per B=1. Every column, including same W in a single B>1 product, is charged cold light AND 1 fJ per real setting. No pump return or amortization. Per-end bank and independent reverse light even at equal W. Optical carriers for a dual-rail IQ writer conservatively priced at two full-scale rails. One-layer isolated includes writing input and output; cascades physically pass the complete first regenerated comb to layer two without another input writer.',
        calibration='0.008/pJ reference at 40 ps assumed; 120 ps per-joule slope kappa/3 for equal delivered energy. Fixed A=0.30. Direct power transmissions TI=TO=0.8 include routing and extension. Pump wall-to-guide .25; signal carrier wall efficiency .4; LO wall-to-detected .25. Rates, coupling, losses, settings and electronics are assumed.',
        optical_model='Rectangular dispersionless common window. Waveguide with real reciprocal QPM phase-matches co-propagating triplets in both directions. Counter-running mixed triplets granted negligible QPM. Facet/router replicas are phase-coherent zero-differential-delay crossfeeds at data, pump and emitted idler; three-wave SFG including backconversion and depletion is solved locally before any idler projection. Periodic-field approximation resolves first-order and remixed frequencies by oversampling. Empirical isolation sweep, not a measured scattering matrix. Common directional insertion loss is already included in TI, TO and pump source efficiency. Any larger loss must be charged separately. Same-band nonlinear reflections and delayed multibounce cavities are unmodeled.',
        geometry='One two-row program per direction. q[a*K+K-1-j]=A*W[row_a,j]. Selected coarse idler a*K+K-1. Reverse data and pump both shifted by +25/3 GHz, giving reverse idler shift +50/3 GHz. Single replicas are moved away from desired output modes in weak mixing. Comb extension conserves integrated photons by splitting each 40 ps packet into three equal-amplitude, contiguous delayed copies using a time switch. Demux + finite-window dual-balanced coherent read, sample/hold and native 40 ps I/Q writer. Guides are counted separately from directional visits. For B=2 service half the row blocks per 1 ns frame, using the two ends for different columns, with split/delayed copies for the second frame.',
        noise='Seeded circular Gaussian high-LO heterodyne model with unit complex vacuum variance plus finite LO signal term and 200 electron-squared electronics variance divided by LO. Matched direct response only; reflects neither distributed quantum noise nor excess source noise. Re-prepare coherent native outputs at each writer. Sampled two-stage metric passes the complete first noisy field through the second layer.',
        omissions='DMA, per-W scalar calibration computation and DAC/shaper cost above 1 fJ/setting, excess noise on lasers and drives, RF and energy of tag shifters, routing/deskew/extender switches beyond the 5 mW common allowance, finite mode sorters, thermal stabilization beyond allowance, bidirectional QPM bandwidth, walkoff, scattering dispersion, amplifier/receiver/writer compression and packaging. Installed guide rate assumes banks and ports accept one fresh pulse per 1 ns. Retaining only selected bins is physical post-guide filtering. This is conditional simulation, no optical demonstration.',
        uncertainty='Seed sweeps indicate finite-panel variation. Filter gate, crossfeed phases/levels, numerical refinement and kappa are independently varied. No yield statistics or rigorous worst-case precision bound.',
        pump_caps=list(CAPS),pump_source_span_limit_thz=6.5,
        criterion='Report deterministic and sampled noisy full-complex single and pair relative RMS, 10% target. The heterogeneous archived controls have narrower energy boundaries and distinct noise models.')
    finding=('The reciprocal guide fits two independent directional jobs without amortizing pump light. '
             'At width 32 and 24 dB coherent leakage, a three-period receiver and frequency offsets '
             'reject first-order crossfeed. The longer packet triples the fresh pump rail. '
             'At 60,000 photons/unit the five-seed two-column median noisy cascade exceeds 10%; '
             'at 180,000 the final five-seed panel passes for both column counts. The +/-4 writer clips aligned outputs.')
    OUT.write_text(json.dumps(dict(settings=settings,checks=checks,rows=rows,finding=finding),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    checks=check()
    rows=[]
    for seed in range(SEED,SEED+5):
        for b in (1,2):
            for v in ('separate','ordinary','tagged'):
                rows.append(run(32,b,v,24,seed))
    save(rows,checks)
    for n in (8,16,32,128):
        for b in (1,2):
            rows.append(run(n,b,'tagged',24,SEED,'archive_pair' if n==8 else 'complex',oversample=6))
    for case in ('null','crest_null','unequal_norm','complex'):
        for v in ('separate','ordinary','tagged'):
            rows.append(run(32,2,v,24,SEED,case))
    for db in (None,20,30,40):
        for v in ('ordinary','tagged'):
            rows.append(run(32,2,v,db,SEED))
    for gate in (1/3,.99,.95):
        rows.append(run(32,2,'tagged',24,SEED,gate=gate))
    for ph in ((0.,0.,0.),(.7,2.8,-2.3),(2.3,-1.7,.8)):
        rows.append(run(32,2,'tagged',24,SEED,phases=ph))
    for k in (.004,.032):
        rows.append(run(32,2,'tagged',24,SEED,kappa=k))
    rows.append(run(32,2,'separate_long',24,SEED))
    rows.append(run(32,2,'tagged',24,SEED,oversample=18))
    checks['fft_10_vs_18_relative_dense_error_change']=abs(rows[-1]['first']['relative_complex_rms']-rows[5]['first']['relative_complex_rms'])
    for seed in range(SEED,SEED+5):
        for b in (1,2):
            for v in ('tagged','separate'):
                rows.append(run(32,b,v,24,seed,photons=180000))
    for b in (1,2):
        rows.append(run(128,b,'tagged',24,SEED,oversample=6))
    rows.append(run(32,2,'tagged',24,SEED,'aligned'))
    checks['five_seed_panel']=[]
    for photons in (60000,180000):
        for b in (1,2):
            for version in ('ordinary','separate','tagged'):
                subset=[r for r in rows if r['case']=='signed' and r['R']==32 and r['B']==b
                        and r['family']==version and r['native_photons_per_unit']==photons
                        and r['reflection_power_isolation_db']==24 and r['analysis_window_fraction']==1.
                        and r['phase_radians']==[.3,-.6,.4] and r['samples_per_3K_fine_bins']==10
                        and r['kappa_per_pj']==KAPPA]
                if not subset:
                    continue
                assert len(subset)==5
                summary=dict(family=version,B=b,native_photons_per_unit=photons,
                             fresh_fj_mac=subset[0]['fresh_fj_mac'],number_of_matrix_pairs=5)
                for key in ('first','cascade','first_with_sampled_noise','cascade_with_sampled_noise'):
                    errors=[r[key]['relative_complex_rms'] for r in subset]
                    summary[key+'_min_median_max']=list(np.quantile(errors,[0,.5,1]))
                checks['five_seed_panel'].append(summary)
    rows.extend(archive_controls((8,16,32,128)))
    save(rows,checks)
