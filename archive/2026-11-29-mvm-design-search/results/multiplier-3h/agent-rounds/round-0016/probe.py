"""Native-frequency counterpropagating Bragg crossbar. Run with campaign Python -B."""
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import expm, toeplitz

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("packet_tools", HERE.parent / "round-0008/probe.py")
packet = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packet)
N, T, SEED = 16, 40., 161126
D = 48
L, NG, GAMMA = .0212, 4.04, 437.
FLIGHT = NG*L/299792458*1e12
A = (.8*L*100)*np.log(10)/20
P = .05  # watts in EACH incident pump
K = 2*GAMMA*L*P*np.exp(-A)
BRIGHT = 60000
UNIT = 6.62607015e-34*299792458/1540e-9*1e12*BRIGHT
PAIRED = [12112773,12112774]
LOSS_DB = 1.30 + 1.0 + .6  # two native sorters, programmable trees, add/drop
SETTINGS = dict(seed=SEED,n=N,pitch_GHz=25,packet_ps=T,frame_ps=1000,photons_per_unit=BRIGHT,
    guide_length_cm=L*100,guide_loss_db_cm=.8,ng=NG,gamma_per_W_m=GAMMA,pump_W_each=P,
    pump_offset_teeth=D,guide_flight_ps=FLIGHT,dimensionless_bragg_coupling=K,
    energy_efficiencies=dict(two_pump_wall=.25,amp_added_light=.121,external_input=.40),
    native_router_and_trees_loss_db=LOSS_DB,extra_loss_per_binary_delay_level_db=.12,
    evidence="Conditional undepleted, phase-matched intermodal contra-directional coupled-mode boundary calculation with a separate backward conjugate idler. All tap trains start with a single finite packet. No measured multi-mode guide.",
    parent="Round 14 flat scalar Kerr failed even with pump guard. Round 15 saved direct/feedback B=3 cascade RMS 0.5634/0.2463; inferred from its two saved rows. FWM semantic 011 supplies material parameters; archived fwm_multiplier_choice.py treats fanout and gain. Perron route allocation is an archived method (semantic/dfg-fwm/perron_routes.py).",
    gates="Both layers, all independent columns: full returned packet complex RMS <=0.10, absolute projected gain <=1 dB, requested power gain <=20 dB. No output fitting.",
    omissions="Fresh-weight compiler/SVD, analog DAC drivers, pump comb generation losses beyond 25%, bias, locks, calibration, switching of bright pump rails, clearing trapped fields, thermal load and external launch excluded. Undepleted pumps, equal group velocities in magnitude, carrier phase matching and stated losses assumed. SPM/XPM detuning and unlisted cubic coupling strengths need measurement. No facility energy claim.")
norm=np.linalg.norm


@lru_cache(None)
def spectrum(m, mismatch, conjugate, periods):
    omega=2*np.pi*np.fft.fftfreq(periods*m,d=T/m)
    h=-A-1j*omega*FLIGHT
    # Forward a, backward b, backward c*. The two backward boundary values at L vanish.
    mat=np.zeros((len(h),3,3),complex)
    mat[:,0,0]=h
    mat[:,1,1]=-h
    mat[:,2,2]=-h+1j*mismatch
    mat[:,0,1]=1j*K
    mat[:,1,0]=-1j*K
    mat[:,0,2]=1j*K*conjugate
    mat[:,2,0]=1j*K*conjugate
    if mismatch == 0.:
        # Co-resonant equal gain and exchange gives a defective generator.
        trans=expm(mat)
    else:
        vals,v=np.linalg.eig(mat)
        trans=(v*np.exp(vals)[:,None,:])@np.linalg.inv(v)
    r=np.linalg.solve(trans[:,1:,1:],-trans[:,1:,:1])[:,:,0]
    through=trans[:,0,0]+np.sum(trans[:,0,1:]*r,axis=1)
    return r[:,0],r[:,1],through


@lru_cache(None)
def device(m,taps,mismatch=30.,conjugate=1.,periods=64):
    b,c,through=spectrum(m,mismatch,conjugate,periods)
    size=len(b)
    rect=np.zeros(size)
    rect[:m]=1
    pulse=np.fft.fft(rect)
    reflected=np.fft.ifft(b*pulse)
    # First projector averages the finite rectangular carrier in each time bin.
    # A delayed reciprocal binary tree selects the receive mode in one gated slot.
    binfield=reflected.reshape(periods,m).mean(axis=1)
    lag_candidates=range(0,10)
    best=None
    for lag in lag_candidates:
        index=lag+np.subtract.outer(np.arange(taps),np.arange(taps))
        overlap=binfield[index%periods]
        u,s,vh=np.linalg.svd(overlap)
        if best is None or s[0]>best[0]:
            best=(s[0],lag,vh[0].conj(),u[:,0])
    _,lag,tx,rx=best
    # At sample j in the output slot, time bin k on receive sums all input bins l.
    tximp=np.zeros(size,complex); rximp=np.zeros(size,complex)
    tximp[np.arange(taps)*m]=tx
    rximp[(-m*(lag+np.arange(taps)))%size]=rx.conj()
    def kernel(spec,receive):
        impulse=np.fft.ifft(spec*np.fft.fft(tximp)*np.fft.fft(receive))
        return toeplitz(impulse[:m],impulse[(-np.arange(m))%size])
    kb=kernel(b,rximp)
    # The stored variable is c*, so a conjugated receive network precedes final conjugation.
    kc=kernel(c,rximp.conj())
    dc=np.mean(kb@np.ones(m))
    kb*=np.exp(-1j*np.angle(dc))
    launched=pulse*np.fft.fft(tximp)
    total=lambda H: float(np.sum(abs(np.fft.ifft(H*launched))**2)/m)
    duration=(taps+lag)*T+FLIGHT
    meta=dict(taps=taps,receive_lag_bins=int(lag),reference_gate_ps=duration,
        source_pj_per_reference_per_crosspoint=P*duration,carrier_overlap=float(abs(dc)),
        useful_packet_power=float(abs(dc)**2),desired_backward_all_time_power=total(b),
        rejected_backward_time_or_shape_power=max(0.,total(b)-abs(dc)**2),
        forward_through_all_time_power=total(through),conjugate_idler_all_time_power=total(c),
        pump_difference_offset_thz=D*.025,phase_mismatch_rad=mismatch,
        delayed_reflection_power_after_1ns=sum(abs(np.fft.ifft(b*launched)[25*m:])**2)/m,
        tx_power_taps=(abs(tx)**2).tolist(),rx_power_taps=(abs(rx)**2).tolist(),
        tx_phase_rad=np.angle(tx).tolist(),rx_phase_rad=np.angle(rx).tolist())
    return kb,kc,meta


def route(w):
    # Positive singular vectors of |W| allocate unit power in each tree.
    u,s,vh=np.linalg.svd(abs(w))
    left,right=abs(u[:,0]),abs(vh[0])
    split=abs(w)*left[:,None]/(s[0]*right[None,:])
    collect=abs(w)*right[None,:]/(s[0]*left[:,None])
    assert np.max(abs(split.sum(axis=0)-1))<1e-10
    assert np.max(abs(collect.sum(axis=1)-1))<1e-10
    def build(p):
        # Each column of p is the leaf distribution of one binary splitter.
        mass=p.copy(); levels=[]
        while len(mass)>1:
            angle=np.arctan2(np.sqrt(mass[1::2]),np.sqrt(mass[::2]))
            levels.append(np.round(angle*1023/(np.pi/2))*(np.pi/2)/1023)
            mass=mass[::2]+mass[1::2]
        amp=np.ones((1,p.shape[1]))
        for ang in reversed(levels):
            amp=np.stack([amp*np.cos(ang),amp*np.sin(ang)],axis=1).reshape(-1,p.shape[1])
        return amp, sum(float(np.sum((2*x/np.pi)**2)) for x in levels)
    a,da=build(split); b,db=build(collect.T)
    return a*b.T*np.sign(w),s[0],da+db,np.max(a*a,axis=0)


def trial(seed,B,case,taps,m=256,mismatch=30.,conjugate=1.,image_drop_db=40.,periods=64):
    kb,kc,dev=device(m,taps,mismatch,conjugate,periods)
    w,v,x=packet.operands(N,B,seed,case)
    waves=np.exp(2j*np.pi*np.arange(N)[:,None]*np.arange(m)/m)
    image=np.exp(2j*np.pi*(2*D)*np.arange(m)/m)
    field=x@waves; target=x
    stages=[]
    loss=LOSS_DB+2*np.ceil(np.log2(taps))*.12
    for depth,weight in enumerate((w,v)):
        mat,alpha,drive,peak_split=route(weight)
        lanes=packet.sort_port(field,N,.30)*waves.conj()[None]
        # Every crosspoint has the same causal kernel in its local carrier frame.
        # Thus summing the 256 frequency-translated responses commutes with convolution.
        peak_pump_ratio=float(np.max(abs(lanes)**2*peak_split[None,:,None])*max(dev['tx_power_taps'])*UNIT/T/P)
        blended=mat@lanes
        main=blended@kb.T
        pc=(blended@kc.T).conj()*image[None,None,:]*10**(-image_drop_db/20)
        pre=packet.combine((main+pc)*waves[None],.30)*10**(-loss/20)
        target=target@weight.T
        freq=np.fft.fft(pre,axis=1,norm='forward')
        req=(alpha/dev['carrier_overlap'])**2*10**(loss/10)
        pin=UNIT*np.sum(abs(freq[:,:N])**2,axis=1)
        noise_floor=1.58*N*UNIT/BRIGHT
        gain=np.maximum(1,np.minimum(np.minimum(100.,req),(4.+noise_floor)/(pin+noise_floor)))
        rng=np.random.default_rng([SEED,seed,depth])
        noise=rng.normal(size=(B,N,2))@np.array([1,1j])
        var=1.58*(gain-1)/BRIGHT
        freq[:,:N]=np.sqrt(gain[:,None])*freq[:,:N]+noise*np.sqrt(var[:,None]/2)
        field=np.fft.ifft(freq,axis=1,norm='forward')
        truth=target@waves
        error=norm(field-truth,axis=1)/norm(truth,axis=1)
        proj=np.sum(truth.conj()*field,axis=1)/np.sum(abs(truth)**2,axis=1)
        delta=freq[:,:N]-target
        # All references ALSO cold-filled per column. One pJ = 1000 fJ.
        pump=dev['source_pj_per_reference_per_crosspoint']*N*N*B/.25
        rails=dict(forward_reference=pump,backward_signed_pump=pump,incoming_W=.001*N*N*B,
                   tree_DAC=.001*2*N*(N-1)*B,tree_capacitors=.010*drive*B,
                   temporal_switch_routing=.005*2*N*taps*np.ceil(np.log2(taps))*B,
                   pump_phase_control=.011*N*N*B,sorter_and_slot_gates=.005*(8*(N-1)+N)*B,
                   restore=float(np.sum((gain-1)*pin+var*UNIT*N)/.121))
        stages.append(dict(max_crosspoint_incident_signal_to_one_pump_power=peak_pump_ratio,rms=float(norm(field-truth)/norm(truth)),column_rms=error.tolist(),
            projected_db=(20*np.log10(abs(proj))).tolist(),phase_rad=np.angle(proj).tolist(),
            full_power_db=(20*np.log10(norm(field,axis=1)/norm(truth,axis=1))).tolist(),
            I_abs_rms=float(np.mean(delta.real**2)**.5),Q_abs_rms=float(np.mean(delta.imag**2)**.5),
            first_row_abs_error=abs(delta[:,0]).tolist(),requested_restore_db=float(10*np.log10(req)),
            applied_restore_db=(10*np.log10(gain)).tolist(),preamp_projected_db=(20*np.log10(abs(
            np.sum(truth.conj()*pre,axis=1)/np.sum(abs(truth)**2,axis=1)))).tolist(),
            off_native_power_over_target=float(np.sum(abs(freq[:,N:])**2)/np.sum(abs(target)**2)),
            fresh_wall_pJ=rails,fresh_fj_mac=1000*sum(rails.values())/(N*N*B)))
    # One additional round-trip guard before reprogramming the next matrix in this bank.
    # The residual in the unpumped guide is sent to dump ports in the idle gap.
    bank_ps=dev['reference_gate_ps']+2*FLIGHT
    banks=int(np.ceil(bank_ps/1000))
    return dict(core_cycle_ps=bank_ps,interleaved_banks_per_layer=banks,
        installed_nonlinear_guides_per_layer=banks*N*N,useful_GMAC_s_per_installed_guide=1/banks,
        useful_MAC_per_guide_visit=1,coherent_data_receivers=0,role='conditional Bragg crossbar',seed=seed,B=B,input=case,samples=m,periods=periods,
        taps=taps,mismatch_rad=mismatch,relative_conjugate_coupling=conjugate,image_drop_db=image_drop_db,
        useful_MAC_per_layer=N*N*B,charged_fresh_real_weight_words=N*N*B,distinct_weights=N*N,
        native_output_values=N*B,guide_visits_per_layer=N*N*B,external_input_optional_wall_pJ=float(UNIT*np.sum(abs(x)**2)/.4),
        device=dev,stages=stages,fresh_fj_mac=float(np.mean([s['fresh_fj_mac'] for s in stages])),
        passed=bool(all(max(s['column_rms'])<=.1 and max(abs(np.array(s['projected_db'])))<=1
                        and s['requested_restore_db']<=20 for s in stages)))


def save(rows,**extra):
    (HERE/'measurements.json').write_text(json.dumps(dict(seed=SEED,settings=SETTINGS,rows=rows,**extra),
                                          indent=1,allow_nan=False)+'\n')


def run():
    rows=[r for r in json.loads((HERE.parent/'round-0014/measurements.json').read_text())['rows']
          if r.get('role')=='archived paired comparison']
    for taps in [1,8]:
        rows.append(trial(SEED,3,'IQ',taps))
        save(rows,finding='Pilot compares direct and delayed temporal-mode collection on the same matrix pair.')
    for seed in PAIRED:
        for B in [1,3]:
            for taps in [8,32]:
                rows.append(trial(seed,B,'signed',taps))
    for seed in range(SEED+1,SEED+9):
        for B in [1,3]:
            for case in ['signed','IQ','null']:
                for taps in [8,32]:
                    rows.append(trial(seed,B,case,taps))
    for taps in [1,4,8,12]:
        for mm in [0.,10.,30.]:
            rows.append(trial(SEED,3,'IQ',taps,mismatch=mm))
    for m,periods in [(384,96),(512,128)]:
        rows.append(trial(SEED,3,'IQ',8,m=m,periods=periods))
    for mismatch in [0.,10.,30.]:
        rows.append(trial(SEED,3,'IQ',32,mismatch=mismatch))
    rows.append(trial(SEED,3,'IQ',32,m=512,periods=128))
    # DC limit of the lossy contra-directional Bragg boundary problem without PC.
    b,c,t=spectrum(256,30.,0.,64)
    g=np.hypot(A,K)
    exact=1j*K*np.sinh(g)/(g*np.cosh(g)+A*np.sinh(g))
    assert abs(b[0]-exact)<1e-10 and np.max(abs(c))<1e-12
    assert np.max(abs(b)**2+abs(t)**2)<1+1e-8
    SETTINGS['bragg_only_check']=dict(analytic_dc_error=float(abs(b[0]-exact)),max_passive_power_return_plus_transmission=float(np.max(abs(b)**2+abs(t)**2)))
    reach=set()
    counts=[]
    for i in range(N):
        for j in range(N):
            tones=[j,j+D,i+D]
            products={a+b-c for a in tones for b in tones for c in tones}
            reach.update(products)
            counts.append(len(products))
    SETTINGS.update(
        compiler="For W, positive leading singular vectors u,v of abs(W) and singular value s program squared fanout |Wij|ui/(s vj) and collection |Wij|vj/(s ui); sign(Wij) sets each backward pump phase to 0 or pi. The resulting field matrix before losses is W/s. Nonnegative splitter probabilities are quantized via 10-bit angles. For structural zeros route zero amplitude; PF split into connected support blocks for disconnected matrices (dense random cases tested).",
        spectral=dict(pump_addresses=list(range(D,D+N)),per_guide_incident_pump_ports=2,
            distinct_pump_teeth=N,pump_span_THz=(N-1)*.025,pump_plus_data_span_THz=(D+N-1)*.025,
            admitting_pump_caps=[64,128,256,516],bragg_backward_native_centers=list(range(N)),
            backward_PC_offsets=list(range(2*D,2*D+N)),bragg_and_PC_span_THz=(2*D+N-1)*.025,
            first_cubic_all_carrier_union_teeth=len(reach),first_cubic_all_offset_range=[min(reach),max(reach)],
            first_cubic_union_span_THz=(max(reach)-min(reach))*.025,
            first_cubic_distinct_centers_per_guide_minmax=[min(counts),max(counts)],
            spectral_scope="All frequency-allowed first-order 2-in/1-out carrier positions from s,p,q, before momentum or modal selection. Only forward s, backward s+q-p and backward conjugating p+q-s envelope channels propagated. Other cubic channels, cascaded products and optical pump leakage unqualified. Pulses have continuous skirts beyond carrier centers."),
        layout="Per installed bank: 256 nonlinear crosspoints, 256 forward and 256 backward pump feed ports with polarization/mode drops and 256 sign controls; 16 programmable 1:16 input trees + 16 reciprocal collection trees (480 variable couplers); two 16-lane native sorters (30 delays/60 switches plus Fourier hybrids); 16 packet extenders + 16 matched delay collectors, each with M tap paths, up to M-1 branching couplers and M-1 joining couplers (passive fan-in into staggered slots requires active time selection). Each delay tree also needs a fast time-bin selector. One output gate per row, one 16-mode amplifier per active output. Two layers independently programmed. No shared W discount. Every column consumes a separate time slot. Frame interleaving switches and idle clearing unpriced.",
        tap_implementation="Normalized spatial splitter weights feed M distinct delays. On transmit, a lossless timed M:1 switch serializes disjoint packets into one spatial lane; on receive a reciprocal 1:M switch sends successive entire bins to delay paths, which overlap at a normalized weighted combiner. This needs fast switch trees and phase trims. Calculations assume ideal switching with the indicated insertion and charge 5 fJ per binary routing level per time bin per lane in each direction.",
        signal_gain="No internal amplifier before reflection or between time bins. Each layer has one native 16-mode output amplifier including saturation 4 pJ, 5 dB NF proxy and paid added light. Its complete output (both quadratures, unamplified nonnative modes and noise) drives the second matrix. External detector/writer zero.",
        validity="Only the designated Bragg and competing conjugating processes propagate. Pump grating would require phase matching beta_s(j)+beta_i(i)=beta_p(j+D)+beta_q(i+D) on each physical route. Constant equal group speeds after carrier phase match is conditional. Finite input-window closed boundary scattering, no dark pump leakage; spontaneous PC noise and nonlinear pump detuning/depletion omitted. Interleave counts assume switches erase residual inter-frame fields. The 40 dB power drop applies to the parasitic backward spatial mode. The FFT is on a long padded time window; receive windows are physically selected.",
        uncertainty="Eight fresh W,V pairs, with one complex ASE realization per panel. Panels share W,V. Quantiles and Wilson intervals are descriptive. No fabricated-device uncertainty distribution assumed.")
    summary=[]
    for taps in [8,32]:
        for case in ['signed','IQ','null']:
            for B in [1,3]:
                part=[r for r in rows if r.get('taps')==taps and r.get('input')==case and
                      r['B']==B and SEED<r['seed']<=SEED+8]
                passed=sum(r['passed'] for r in part)
                frac=passed/len(part); z=1.96; zz=z*z/len(part)
                lohi=(frac+zz/2+np.array([-1,1])*z*np.sqrt(frac*(1-frac)/len(part)+zz/(4*len(part))))/(1+zz)
                stages=[st for r in part for st in r['stages']]
                proj=[g for st in stages for g in st['projected_db']]
                summary.append(dict(taps=taps,input=case,B=B,n=len(part),passed=passed,wilson95=np.clip(lohi,0,1).tolist(),
                    cascade_rms_q10_q50_q90=np.quantile([r['stages'][1]['rms'] for r in part],[.1,.5,.9]).tolist(),
                    restored_gain_db_minmax=[min(proj),max(proj)],requested_restore_db_minmax=[min(s['requested_restore_db'] for s in stages),max(s['requested_restore_db'] for s in stages)],
                    fresh_fj_mac_median=float(np.median([r['fresh_fj_mac'] for r in part]))))
    save(rows,summary=summary,finding='Increasing coherent pulse duration recovered Bragg overlap at a steep cost in cold reference energy, delay hardware and interleaved banks. Complex holdouts, signed holdouts, nulls, and matched controls are scored separately.')

if __name__=='__main__':
    run()
