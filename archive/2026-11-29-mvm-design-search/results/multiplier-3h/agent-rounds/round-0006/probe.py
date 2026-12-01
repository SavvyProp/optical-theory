"""Finite-packet optical row collection by a switched cyclic-delay interleaver."""
import argparse
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
spec = importlib.util.spec_from_file_location("mirrored", HERE.parent / "round-0005/probe.py")
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
SEED = 631926
PITCH, T, BRIGHT = 25., 40., 60000.
ANCHOR = 4 * (np.pi/2) / np.arcsin(np.sqrt(.468))
N = 16
CAPS = [64, 128, 256, 516]
LIMIT = 100.
EDGE_FJ = 5.  # 0.5 C V^2 at 10 fF, 1 V per transition
OUT = HERE / 'measurements.json'


@lru_cache(maxsize=64)
def collector(n, m, kind, edge, loss, bins, phase=0.):
    """Response in the retained 40 ps frame to each unit-energy stored row."""
    j = old.modes(n)
    dt = T/m
    t = (np.arange(m)+.5)*dt
    waves = np.exp(2j*np.pi*j[:,None]*np.arange(m)/m)
    if kind == 'stair':
        centers = (np.arange(m)//(m//bins))*(m//bins)+(m//bins-1)/2
        return np.sqrt(.90*(T/bins)/(T/bins+.1))*np.exp(2j*np.pi*j[:,None]*centers/m)
    waves *= np.sqrt(T/(T+.1))
    delta = n//2
    while delta:
        shift = m//(2*delta)
        delay = T/(2*delta)
        if kind == 'linear':
            delayed = np.roll(waves,shift,axis=1)
            delayed[:,:shift] = 0  # finite window is gated at EACH stage
        else:
            # The switch angle goes from 0 to pi/2 over the full specified edge.
            def amplitude(distance):
                if edge == 0:
                    return np.ones(m)
                return np.sin((np.pi/2)*np.clip(.5+distance/edge,0,1))
            u = (t-delay) % T
            delayed = np.roll(waves,shift,axis=1)*amplitude(abs(u-(T-delay)))*amplitude(abs(t-delay))
        base = j[0]+np.arange(n)%delta
        sign = 1-2*((np.arange(n)//delta)%2)
        phase_sign = np.where((np.arange(n)%delta)%2==0,1.,-1.)
        rotation = sign*np.exp(2j*np.pi*base*delay/T+1j*phase*phase_sign)
        waves = (waves+rotation[:,None]*delayed)*(.5*10**(-loss/20))
        delta //= 2
    return waves


def switches(n, kind, bins):
    # Each of two gates per wrapped arm changes state then resets in the idle part of the frame.
    return 2*(bins-1) if kind=='stair' else 4*(n-1) if kind=='wrap' else 0


def make_program(w,m,h,peak):
    previous = old.TARGET_PEAK
    try:
        old.TARGET_PEAK=peak
        return old.programs(w,m,h,'continuous',1.,1.25)
    finally:
        old.TARGET_PEAK=previous


def budget_coeff(w,p,q,response,drive,energy,fixed):
    """Input-independent expected electrical cost for an isotropic unit-brightness input.
    Only the tiny source-drive correction is chosen from this model; report the actual bill."""
    n,m = p.shape
    j = old.modes(n)
    pp,qq = p*drive,q*drive
    coeff = old.spectrum(old.weak(pp,qq,1.))[:,(-j)%m]
    beta = np.sum(coeff*w,axis=1)/np.maximum(np.sum(w*w,axis=1),1e-30)
    diag = old.spectrum(response)[np.arange(n),j%m]
    trans = old.TI*old.TC*T/(T+.1)
    raw = abs(beta*diag)**2*trans
    required = np.divide(1.,raw,out=np.zeros(n),where=np.linalg.norm(w,axis=1)>0)
    total = required.sum()
    split = required/max(total,1e-30)
    gain = min(LIMIT,max(total,1.))
    var = 1.58*(gain-1)/BRIGHT
    pump_pj = energy*.5*np.mean(abs(pp)**2+abs(qq)**2,axis=-1).sum()/old.ETA_P
    amp_est = ((gain-1)*trans*np.sum(split*np.sum(abs(coeff)**2,axis=1))+n*var)*BRIGHT*old.HS/old.ETA_A
    return pump_pj+amp_est+fixed, (split,gain,var,beta,diag,pump_pj,total)


def stage(w,x,rng,*,kind,h,edge,loss,energy,bins,steps,noise,match,lam,phase,peak,wall_target=None):
    n,m = w.shape[0],x.shape[1]
    b = len(x)
    j = old.modes(n)
    response = collector(n,m,kind,edge,loss,bins)
    p,q,d,trunc,pw = make_program(w,m,h,peak)
    setting_pj = .002*2*n*pw
    wire_pj = .001*n*n
    sw_pj = switches(n,kind,bins)*EDGE_FJ*.001
    fixed = setting_pj+wire_pj+sw_pj
    drive = 1.
    if wall_target is not None or (match and kind != 'stair'):
        parent = collector(n,m,'stair',edge,loss,bins)
        target = budget_coeff(w,p,q,parent,1.,energy,setting_pj+wire_pj+
                              switches(n,'stair',bins)*EDGE_FJ*.001)[0]
        if wall_target is not None:
            target=wall_target
        # Fix the entire W-only isotropic estimated rail budget to the staircase's.
        lo,hi=.85,1.15
        assert budget_coeff(w,p,q,response,lo,energy,fixed)[0] < target < budget_coeff(w,p,q,response,hi,energy,fixed)[0]
        for _ in range(14):
            mid = (lo+hi)/2
            if budget_coeff(w,p,q,response,mid,energy,fixed)[0] < target:
                lo=mid
            else:
                hi=mid
        drive=(lo+hi)/2
    nominal,(split,gain,var,beta,diag,pump_pj,required)=budget_coeff(w,p,q,response,drive,energy,fixed)
    phot = energy/(2*old.HP)
    s = np.zeros((4,n,b,m),complex)
    s[0] = x[None,:,:]*np.sqrt(old.TI*BRIGHT/phot*split)[:,None,None]
    s[2] = (drive*p)[:,None,:]
    s[3] = (drive*q)[:,None,:]  # row carrier shift removed analytically (local rotating frame)
    before = np.mean(abs(s)**2,axis=-1)
    s=old.propagate(s,lam,steps)
    after = np.mean(abs(s)**2,axis=-1)
    cap = old.TC*T/(T+.1)
    pre = s[1].mean(axis=-1).T*np.sqrt(cap*phot/BRIGHT)*np.exp(-1j*np.angle(beta*diag))
    out = np.sqrt(gain)*pre
    if noise:
        out += np.sqrt(var/2)*(rng.normal(size=out.shape)+1j*rng.normal(size=out.shape))
    realized_response=collector(n,m,kind,edge,loss,bins,phase)
    y = out@realized_response
    amp = ((gain-1)*np.sum(abs(pre)**2)+n*b*var)*BRIGHT*old.HS/old.ETA_A
    rails = dict(two_fresh_pumps=b*pump_pj,incoming_coefficients=b*wire_pj,
                 complex_pump_settings=b*setting_pj,switch_edges=b*sw_pj,signal_gain_and_selected_ASE=amp)
    programs=set()
    raw=set()
    paths=0
    for rr,parity in enumerate(d):
        ap=np.arange(-h,h+1)
        aq=parity-ap-(j[rr] if kind!='stair' else 0)
        programs.update(ap); programs.update(aq)
        diff=ap[:,None]-aq
        raw.update(np.unique(j[:,None]+np.unique(diff)))
        paths+=int(np.isin(diff,(j[rr] if kind!='stair' else 0)-j).sum())
    diagspec=old.spectrum(response)[np.arange(n),j%m]
    route_err=np.linalg.norm(response/diagspec[:,None]-old.launch(np.eye(n),j,m))/np.sqrt(n*m)
    return y,dict(expected_wall_pj_per_vector=nominal, measured_model_wall_pj=rails,
                  partial_fj_mac=1000*sum(rails.values())/(n*n*b),drive_amplitude=drive,
                  required_gain_db=10*np.log10(required),applied_gain_db=10*np.log10(gain),
                  gain_capped=bool(required>LIMIT),routed_unit_basis_relative_rms=route_err,
                  router_min_max_native_power=(abs(diagspec)**2)[[np.argmin(abs(diagspec)),np.argmax(abs(diagspec))]].tolist(),
                  emitted_idler_photons=after[1].sum()*phot,captured_idler_photons_before_capture_loss=np.sum(abs(s[1].mean(axis=-1))**2)*phot,
                  output_photons=BRIGHT*np.sum(np.mean(abs(y)**2,axis=-1)),ASE_per_complex_stored_mode_photons=var*BRIGHT,
                  peak_mean_pump_depletion=float(np.max((before[2]-after[2])/before[2])),
                  relative_signal_plus_idler_conservation=float(np.max(abs(after[0]+after[1]-before[0])/np.maximum(before[0],1e-20))),
                  pump_source_union=len(programs),pump_sources_span_THz=(max(programs)-min(programs))*PITCH/1000,
                  passing_tooth_caps=[c for c in CAPS if len(programs)<=c and (max(programs)-min(programs))*PITCH/1000<=6.5],
                  pump_teeth_per_arm=pw,raw_first_order_teeth_per_row=n+2*(pw-1),raw_first_order_union_teeth=len(raw),
                  raw_first_order_union_span_THz=(max(raw)-min(raw))*PITCH/1000,
                  native_input_first_order_triplets=b*n*n*pw**2,native_triplets_landing_in_captured_modes=b*paths,
                  pump_truncation_fraction=trunc)


def trial(seed,b,kind,case='signed',n=N,m=512,steps=24,h=23,edge=.30,loss=.20,energy=ANCHOR,bins=128,
          noise=True,match=True,lam=1.,phase=0.,peak=.94,budgets=(None,None)):
    w,v,x = old.operands(seed,n,b,case)
    j=old.modes(n)
    rng=np.random.default_rng(np.random.SeedSequence([seed,269,b]))
    opts=dict(kind=kind,h=h,edge=edge,loss=loss,energy=energy,bins=bins,steps=steps,noise=noise,match=match,lam=lam,phase=phase,peak=peak)
    first,a=stage(w,old.launch(x,j,m),rng,wall_target=budgets[0],**opts)
    second,c=stage(v,first,rng,wall_target=budgets[1],**opts)
    t1=x@w.T; t2=t1@v.T
    y=old.spectrum(first)[:,j%m]; z=old.spectrum(second)[:,j%m]
    f=old.field(second,old.launch(t2,j,m))
    return dict(family=kind,seed=seed,R=n,K=n,B=b,case=case,settings=opts,external_expected_wall_targets_pj=budgets,grid=m,
                useful_real_MACs_per_layer=n*n*b,unique_input_weights_per_layer=n*n,charged_input_weights_per_layer=n*n*b,
                independent_columns=b,native_outputs_per_layer=n*b,guide_visits_per_layer=n*b,
                installed_nonlinear_guides_per_layer=n,giga_MAC_s_per_installed_guide=n,
                first=a,second=c,first_native=old.field(y,t1),cascade_native=old.field(z,t2),
                first_full=old.field(first,old.launch(t1,j,m)),cascade_full=f,
                cascade_outside_native_power_fraction=1-np.sum(abs(z)**2)/np.sum(np.mean(abs(second)**2,axis=-1)),
                first_null_row_absolute_error=float(abs(y[:,0]-t1[:,0]).max()) if case=='null' else None,
                pass_precision_and_gain=f['rms']<=.10 and abs(f['projected_gain_db'])<=1 and abs(old.field(y,t1)['projected_gain_db'])<=1,
                partial_fj_mac=(a['partial_fj_mac']+c['partial_fj_mac'])/2,
                optional_external_input_generated_wall_pj=np.sum(abs(x)**2)*BRIGHT*old.HS/.4)


SETTINGS=dict(seed=SEED,pitch_GHz=PITCH,frame_ps=1000.,active_period_ps=T,photons_per_unit=BRIGHT,
              primary_total_pi2_pj=ANCHOR,photon_pj=old.HS,native_gain_target_db=0.,per_part_gain_cap_db=20.,
              cap_teeth=CAPS,source_span_limit_THz=6.5,wall_efficiencies=dict(pumps=.25,loaded_signal_amplifier=.121),
              evidence='Simulated four-envelope Kerr exchange and conditional finite-frame photonic network. No measured device.',
              parent='Read round-0005/probe.py and measurements.json. Its 8-pair signed panel passed full RMS <= .1 on 5/8 for each B. Median .0986 and .0959. It used a 2 pJ pi/2 anchor; the primary test here uses 8.340036 pJ inferred from the archived .468 isolated-pair conversion at 4 pJ. Paired parent reruns use the same anchor.',
              compile='Use round-five crest completion, continuous square-root mirrored pump, scalar Kerr precompensation and finite bandwidth. For leaf r, shift Q teeth by -j_r at 25 GHz: the idler now has its row dot product at j_r. The four-envelope equations are exactly carrier-gauge covariant without dispersion. Each capture memory selects the flat complex 40 ps mode at its own carrier. Emit into that same mode. Capture and release efficiency T/(T+0.1 ps).',
              router='Combine rows separated by 8,4,2,1 bins successively through 50:50 Mach-Zehnders, trimming arm phase by the residue class. Delayed arm implements finite-frame cyclic shift T/16,T/8,T/4,T/2. A timed input switch and timed output switch choose actual delays tau or T+tau for the two packet segments; the straight arm delays T. Every stage gates its retained T-window, with all wrong-port and out-of-frame energy dumped. The two finite switch transitions multiply FIELD amplitudes. A full stage takes one common 40 ps latency plus propagation; use common optical phase across wraps. Linear control grants aligned direct and ordinary delayed arms with all tails dumped at each step.',
              optimization='For each unseen W, match a W-only estimated wall budget to that matrix on the parent staircase by bisection on both pump field amplitudes. Includes expected isotropic signal load and selected ASE, switch transitions, program settings and incoming W. Report the actual cost on each independent X with the same finite 20 dB gain ceiling. Realized bill can differ from design budget. No correction fit to X or cascade outputs.',
              workload='Two independent signed Gaussian N x N matrices with entry variance 1/N. Independent bounded real inputs and optional complex, row-null and crest inputs. B columns run sequentially, reissue fresh W and all pump fields every vector, no reuse credit. For two layers charge 2*N*N*B. Complex stress cases retain the same conservative useful count. Full emitted time waveform drives the next layer. Coordinate projection and I/Q errors reported separately.',
              parts='Per layer N parallel nonlinear guides, 2N shaper ports, N frequency-selective memories, N gain/phase channels, one programmable 1:N splitter. Wrap uses N-1 interferometers (2 couplers each), 2(N-1) timing switches, N-1 straight delays and 2(N-1) switched delay paths plus dump gates/ports. Stair uses 128 ports, 448 fixed butterflies, 128 delays and a 127-node serializer. Two complete layer banks; 1 Gvector/s conditional on programming/reset. Conditional .2 dB whole-tree-stage loss, .3 ps transition and 5 fJ/edge. Output window selection and idle reset assumed. No external receiver/LO or data rewrite.',
              accounting='1 fJ per incoming real W, 2 fJ per programmed complex tooth per arm, no free reloads. At 8 bits/W, 16x16 fresh at 1 Gvector/s requires 2.048 Tbit/s/layer excluding framing; these are interface accounting assumptions, not quantization simulations. Optical input supplied. Conversion rail includes both physical fresh pumps, multiplier outputs remain optical. ASE nsp=1.58 per selected complex mode.',
              omissions='Dispersion, mode crosstalk, gate pedestal, microwave delivery/static drive, filter and memory-control drive, phase/frequency stabilization, compiler/weight transport, distribution losses beyond lumped models, amplifier bias, wideband ASE, signal launch unless specified. Per extra mW/layer at N=16 add 3.90625 fJ/MAC. Synthetic pulse gating has no hard spectral cutoff; raw triplet count is first-order with native input, distinct from in-band outputs and useful MACs.',
              prior_archive='archive/2026-11-25-mvm/README.md and notes/scattering_multipliers.md; design/hankel-systems.md; results/native-width-comparison/round-001/scaling.json')


def save(rows):
    panel=[]
    for b in (1,3):
        for kind in ('stair','wrap'):
            sub=[r for r in rows if r.get('role')=='holdout' and r['B']==b and r['family']==kind]
            if sub:
                panel.append(dict(B=b,family=kind,count=len(sub),passes=sum(r['pass_precision_and_gain'] for r in sub),
                                  rms_min_median_max=np.quantile([r['cascade_full']['rms'] for r in sub],[0,.5,1]).tolist(),
                                  mean_fj_mac=np.mean([r['partial_fj_mac'] for r in sub])))
    alternatives=[]
    for role in ('full-aperture staircase at matched budget','lower-energy panel','lower-energy full-aperture staircase'):
        for kind in ('stair','wrap'):
            for b in (1,3):
                sub=[r for r in rows if r.get('role')==role and r['family']==kind and r['B']==b]
                if sub:
                    alternatives.append(dict(role=role,B=b,family=kind,count=len(sub),
                        passes=sum(r['pass_precision_and_gain'] for r in sub),mean_fj_mac=np.mean([r['partial_fj_mac'] for r in sub]),
                        median_full_rms=np.median([r['cascade_full']['rms'] for r in sub])))
    pairs=[]
    for b in (1,3):
        revised=[r for r in rows if r.get('role')=='holdout' and r['family']=='wrap' and r['B']==b]
        if not revised:continue
        parent=[next(s for s in rows if s.get('role')=='holdout' and s['family']=='stair' and s['seed']==r['seed'] and s['B']==b) for r in revised]
        costs=np.array([r['partial_fj_mac']-s['partial_fj_mac'] for r,s in zip(revised,parent)])
        delta=np.array([r['cascade_full']['rms']-s['cascade_full']['rms'] for r,s in zip(revised,parent)])
        rng=np.random.default_rng(7355)
        boot=np.mean(rng.choice(delta,(4000,len(delta))),axis=1)
        pairs.append(dict(B=b,paired_model_cost_delta_fj_mac_range=[min(costs),max(costs)],
                          mean_paired_RMS_change=np.mean(delta),paired_mean_bootstrap_95pct=np.quantile(boot,[.025,.975]).tolist(),
                          peak_source_teeth=max(r[s]['pump_source_union'] for r in revised for s in ('first','second')),
                          projected_cascade_gain_db_range=[min(r['cascade_full']['projected_gain_db'] for r in revised),
                                                          max(r['cascade_full']['projected_gain_db'] for r in revised)]))
    OUT.write_text(json.dumps(dict(seed=SEED,settings=SETTINGS,rows=rows,panel=panel,paired_summary=pairs,alternative_panels=alternatives,
                                   finding=SETTINGS.get('completed_finding','Pilot: finite-window ordinary delays lose row interference at packet boundaries. Cyclic switching restores the native field in the model.')),
                              indent=1,allow_nan=False,default=lambda x:x.item())+'\n')


def serial_propagate(pump,ref,data,lam,steps=32):
    # Conjugating, nondegenerate parametric FWM used in the archived serial loop.
    # All four fields are photon-flux normalized at common representative photon energy.
    shape=data.shape
    st=np.stack((data.copy(),np.zeros_like(data),np.broadcast_to(pump,shape).copy(),
                 np.full(shape,ref,dtype=complex)))
    def rhs(a):
        d,i,p,q=a
        nonlinear=np.stack((p*q*i.conj(),p*q*d.conj(),d*i*q.conj(),d*i*p.conj()))
        u=abs(a)**2
        return -1j*(nonlinear+lam*(u.sum(axis=0)-.5*u)*a)
    dz=np.arcsinh(np.sqrt(.468))/(.05*steps)
    for _ in range(steps):
        k=rhs(st); l=rhs(st+dz*k/2); v=rhs(st+dz*l/2)
        st+=dz*(k+2*l+2*v+rhs(st+dz*v))/6
    return st[1]


def serial_control(seed,rows):
    import sys
    sys.path.insert(0,str(ROOT/'models'))
    from repeated_hankel_screen import _fit_supplied
    from mvm_scaling_comparison import _fwm_controls
    ctrl=_fwm_controls(PITCH)
    n=N; m=256
    idx=np.add.outer(np.arange(n),np.arange(n))
    w,v,_=old.operands(seed,n,1,'signed')
    unit=np.sqrt(BRIGHT*old.HS/T)
    budget=next(r for r in rows if r['family']=='stair' and r['role']=='holdout' and r['seed']==seed and r['B']==1)
    mats=[]
    for stage_id,mat in enumerate((w,v)):
        taps,fit=_fit_supplied(mat,seed+stage_id)
        depth=len(taps)
        # Redistribute scalar factor amplitudes to keep ideal isotropic intermediate powers flat.
        prod=np.eye(n)
        for step,f in enumerate(taps):
            prod=f[idx]@prod
            if step+1<depth:
                scale=np.sqrt(n)/np.linalg.norm(prod)
                prod*=scale; taps[step]*=scale; taps[step+1]/=scale
        mats.append((taps,fit))
    variants=[('archive_powers',0.),('matched_partial_budget',1.)]
    result=[]
    for policy,lam in variants:
        programs=[]
        for stid,(taps,fit) in enumerate(mats):
            def compile_at(power):
                C=np.eye(n,dtype=complex)
                estimated=0.; ops=[]
                for step,f in enumerate(taps):
                    amp=np.sqrt(power*ctrl['total_weight_mw']/1000)
                    ref=np.sqrt(power*ctrl['reference_mw']/1000)
                    pump=old.launch(f/np.linalg.norm(f),np.arange(2*n-1),m)*amp
                    ret=10**(-.4/20) if step+1<len(taps) else 1.
                    weak=serial_propagate(pump,ref,np.ones(m,complex)*1e-8,lam)/1e-8
                    mat=old.spectrum(weak)[idx]*ret
                    goal=f[idx]
                    beta=np.vdot(goal,mat)/np.vdot(goal,goal)
                    g=min(100.,max(1.,1/max(abs(beta)**2,1e-24)))
                    trim=min(1.,1/max(abs(beta),1e-12))*np.exp(-1j*np.angle(beta))
                    pre=mat@C.conj()@mat.conj().T
                    var=1.58*(g-1)/BRIGHT
                    estimated+=((g-1)*np.trace(pre).real+var*n)*BRIGHT*old.HS/old.ETA_A
                    C=abs(trim)**2*(g*pre+var*np.eye(n))
                    ops.append((pump,ref,ret,g,trim,var))
                pump_cost=power*len(taps)*ctrl['both_pump_rails_wall_pj_per_visit']
                fixed=.001*(n*n+taps.size)
                return estimated+pump_cost+fixed,ops,pump_cost,fixed
            common=budget[['first','second'][stid]]['expected_wall_pj_per_vector']
            power=1.
            if policy=='matched_partial_budget':
                lo,hi=.05,2.
                while compile_at(hi)[0]<common and hi<4:
                    hi*=1.1
                assert compile_at(lo)[0]<common<compile_at(hi)[0]
                for _ in range(12):
                    mid=(lo+hi)/2
                    if compile_at(mid)[0]<common:lo=mid
                    else:hi=mid
                power=(hi+lo)/2
            nominal,ops,pc,fc=compile_at(power)
            programs.append((ops,pc,fc,fit,power,nominal))
        for b in (1,3):
            _,_,x=old.operands(seed,n,b,'signed')
            y=x.astype(complex)
            stages=[]
            rng=np.random.default_rng(np.random.SeedSequence([seed,269,b]))
            for ops,pc,fc,fit,power,nominal in programs:
                gainwall=0.
                for pump,ref,ret,g,trim,var in ops:
                    idler=serial_propagate(pump,ref,old.launch(y,np.arange(n),m)*unit,lam)
                    pre=old.spectrum(idler)[:,:n]*ret/unit
                    gainwall+=((g-1)*np.sum(abs(pre)**2)+var*n*b)*BRIGHT*old.HS/old.ETA_A
                    y=trim*(np.sqrt(g)*pre+np.sqrt(var/2)*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape)))
                stages.append(dict(fit=fit,source_power_multiple=power,expected_wall_pj_per_vector=nominal,
                                   pump_wall_pj=pc*b,weights_plus_settings_wall_pj=fc*b,gain_wall_pj=gainwall,
                                   partial_fj_mac=1000*((pc+fc)*b+gainwall)/(n*n*b),
                                   max_applied_gain_db=10*np.log10(max(o[3] for o in ops))))
                if len(stages)==1:
                    first=old.field(y,x@w.T)
            full=old.field(y,x@w.T@v.T)
            result.append(dict(family='serial repeated-Hankel FWM',policy=policy,scalar_kerr=lam,
                               seed=seed,R=n,K=n,B=b,guide_visits_per_layer=depth*b,installed_guides_per_layer=4,
                               useful_MAC_per_visit=n*n/depth,GMAC_per_s_per_installed_guide=64,
                               useful_real_MACs_per_layer=n*n*b,charged_input_weights_per_layer=n*n*b,native_outputs_per_layer=n*b,
                               unique_programmed_teeth=2*n-1,additional_stationary_reference_teeth=1,
                               programmed_span_THz=(2*n-2)*PITCH/1000,all_tooth_caps=CAPS,
                               raw_idler_teeth=3*n-2,native_first_order_triplets_per_layer=depth*n*(2*n-1)*b,
                               first_native=first,cascade_full=full,stages=stages,
                               pass_precision_and_gain=full['rms']<=.10 and abs(full['projected_gain_db'])<=1 and abs(first['projected_gain_db'])<=1,
                               partial_fj_mac=np.mean([r['partial_fj_mac'] for r in stages]),
                               scope='Same supplied W,V,X, N, pitch, brightness and gain cap. Bounded dense inverse fits, scalar-balanced ideal prefixes, actual depleted parametric four-envelope solver and W-only small-signal scalar per pass. Ideal finite-frame Fourier projector retains all selected I/Q modes and drops the rest. Subsequent gain emits only these modes. An ideal full finite-frame selector is favorable. Archive uses 320 ps per visit; ten visits need 4 interleaved cores for 1 Gvector/s. Reference is on its own optical band. Pump/conjugator spontaneous noise and control drive unpriced.'))
    return result


def sfg_control(seed,b):
    import sys
    sys.path.insert(0,str(ROOT/'models'))
    from grouped_circular import best_branches, operating_point, program, transfer
    from recirculating_circular import SLOPE_PER_PJ
    n=N
    w,v,x=old.operands(seed,n,b,'signed'); y=x.copy()
    rng=np.random.default_rng(np.random.SeedSequence([seed,269,b]))
    branches=best_branches(n)
    stages=[]
    for mat in (w,v):
        calc=transfer(mat,branches)
        q=8*branches**2*sum(np.sum(abs(p)**2) for _,p in program(mat,branches))
        gain=100.
        pre=y@calc.T/np.sqrt(gain)
        var=1.58*(gain-1)/BRIGHT
        amp=((gain-1)*np.sum(abs(pre)**2)+var*n*b)*BRIGHT*old.HS/old.ETA_A
        pump=b*q/(gain*SLOPE_PER_PJ*old.ETA_P)
        fixed=.003*n*n*b
        stages.append(dict(amp_pj=amp,pump_pj=pump,weight_plus_settings_pj=fixed,applied_gain_db=20.,
                           conditional_partial_fj_mac=1000*(amp+pump+fixed)/(n*n*b),
                           algebraic_operator_rms=old.normerr(calc,mat)))
        y=np.sqrt(gain)*pre+np.sqrt(var/2)*(rng.normal(size=pre.shape)+1j*rng.normal(size=pre.shape))
        if len(stages)==1:first=old.field(y,x@w.T)
    return dict(family='grouped circular SFG',R=n,K=n,B=b,seed=seed,scope='Ideal fold, frequency translation and weak flat conversion. Native fields plus ASE only; physical finite-frame output unverified. No collapse of quadratures. Pump slope 0.008 per delivered pJ independent SFG calibration. Omitted terminal hardware and switching rail.',
                stages=stages,resources=operating_point(n,branches),first_native=first,cascade_native=old.field(y,x@w.T@v.T),
                partial_fj_mac=np.mean([s['conditional_partial_fj_mac'] for s in stages]),useful_real_MACs_per_layer=n*n*b,
                charged_input_weights_per_layer=n*n*b,native_outputs_per_layer=n*b,guide_visits_per_layer=n*b)


def finish(rows):
    low=[r for r in rows if r.get('role')=='lower-energy panel' and r['family']=='stair']
    for base in low:
        budget=tuple(base[k]['expected_wall_pj_per_vector'] for k in ('first','second'))
        r=trial(base['seed'],base['B'],'stair',h=31,peak=.88,budgets=budget)
        r['role']='lower-energy full-aperture staircase'
        rows.append(r)
    a=[r for r in rows if r.get('role')=='lower-energy panel' and r['family']=='wrap']
    c=[r for r in rows if r.get('role')=='lower-energy full-aperture staircase']
    SETTINGS['completed_finding']=(
        f"At {np.mean([r['partial_fj_mac'] for r in a]):.1f} modeled fresh fJ/MAC, the cyclic tree passed the 10% full-packet "
        f"two-layer target and +/-1 dB gain test in {sum(r['pass_precision_and_gain'] for r in a)}/{len(a)} paired batch cases "
        f"(eight independent W,V pairs, B=1 and 3). The full-aperture staircase passed "
        f"{sum(r['pass_precision_and_gain'] for r in c)}/{len(c)} at matched expected energy. One width-128 stress failed the 20 dB gain cap.")
    SETTINGS['uncertainty']='The eight matrix pairs are independent across seeds and shared between B values and circuits. One common ASE realization per paired workload. Paired percentile bootstrap resamples the eight pairs within each B, 4000 times, seed 7355. These intervals describe the sampled model, excluding parameter and device uncertainty. Static phase stress applies signed opposite arm offsets to alternate residue classes after nominal calibration.'
    save(rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--pilot',action='store_true')
    args=ap.parse_args()
    rows=[]
    for kind in ('linear','stair','wrap'):
        r=trial(SEED,1,kind,case='iq')
        r['role']='initial falsifier'
        rows.append(r); save(rows)
        print(kind,r['cascade_full']['rms'],r['partial_fj_mac'],flush=True)
    if not args.pilot:
        for seed in range(SEED+10,SEED+18):
            for b in (1,3):
                for kind in ('stair','wrap'):
                    r=trial(seed,b,kind)
                    r['role']='holdout'; rows.append(r)
            save(rows)
        print(json.loads(OUT.read_text())['panel'],flush=True)
        for b in (1,3):
            rows.append(sfg_control(SEED+10,b))
        for case in ('iq','null','crest'):
            for kind in ('stair','wrap'):
                rows.append(trial(SEED+25,3,kind,case=case))
        for kwargs in [dict(edge=0.), dict(edge=1.),dict(edge=2.),dict(loss=.6),dict(phase=.06),
                       dict(lam=.97),dict(lam=1.03),dict(energy=2.),dict(h=31),dict(peak=.80),
                       dict(m=1024,steps=48),dict(m=2048,steps=64)]:
            r=trial(SEED,1,'wrap',case='iq',**kwargs); r['role']='one-factor sensitivity'; rows.append(r)
        # Exact frame transform in the lossless, zero-edge route including finite release efficiency.
        j=old.modes(N)
        ideal=collector(N,512,'wrap',0.,0.,128)
        exact=old.launch(np.eye(N),j,512)*np.sqrt(T/(T+.1))
        SETTINGS['ideal_cyclic_tree_basis_max_abs_residual']=float(abs(ideal-exact).max())
        assert SETTINGS['ideal_cyclic_tree_basis_max_abs_residual']<1e-12
        save(rows)
        # Parent can devote the entire 64-tooth ceiling to pump approximation.
        # Give this stronger control the identical per-W rail target used in the main paired trial.
        for seed in range(SEED+10,SEED+18):
            for b in (1,3):
                base=next(r for r in rows if r.get('role')=='holdout' and r['family']=='stair' and r['seed']==seed and r['B']==b)
                budget=tuple(base[k]['expected_wall_pj_per_vector'] for k in ('first','second'))
                wide=trial(seed,b,'stair',h=31,budgets=budget)
                wide['role']='full-aperture staircase at matched budget'
                rows.append(wide)
                for kind in ('stair','wrap'):
                    r=trial(seed,b,kind,peak=.88)
                    r['role']='lower-energy panel'
                    rows.append(r)
            save(rows)
        for kind in ('stair','wrap'):
            r=trial(SEED+12,1,kind,n=128,m=2048,steps=32,h=63,bins=512)
            r['role']='width-128 gain-cap falsifier'
            rows.append(r)
        # Explicit carrier-shift check using unreduced physical envelopes.
        n=16;m=512;j=old.modes(n); w,_,x=old.operands(SEED,n,1,'iq')
        p,q,*_=make_program(w,m,23,.94)
        shift=np.exp(2j*np.pi*j[:,None]*np.arange(m)/m)
        inp=old.launch(x,j,m)*.01
        s=np.stack((np.broadcast_to(inp,p.shape),np.zeros_like(p),p,q))
        native=old.propagate(s.copy(),1.,32)[1]
        s[3]*=shift.conj()
        physical=old.propagate(s,1.,32)[1]
        SETTINGS['explicit_shift_relative_field_residual']=old.normerr(physical,native*shift)
        assert SETTINGS['explicit_shift_relative_field_residual']<1e-10
        settings_route=collector(16,512,'wrap',.3,.2,128)
        SETTINGS['largest_measured_power_transmission_of_row_to_waveform_operator']=float(np.linalg.norm(settings_route/np.sqrt(512),2)**2)
        assert SETTINGS['largest_measured_power_transmission_of_row_to_waveform_operator']<=1.
        save(rows)
        for seed in (SEED+10,SEED+11):
            rows.extend(serial_control(seed,rows)); save(rows)
        finish(rows)
        print('completed',len(rows),flush=True)
