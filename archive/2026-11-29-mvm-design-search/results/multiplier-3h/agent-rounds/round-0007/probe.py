"""Fresh-W finite-packet sum of delay-separated temporal multipliers (Toeplitz in frequency)."""
import json
from pathlib import Path
import numpy as np
from scipy.signal import lfilter

HERE = Path(__file__).resolve().parent
SEED = 631936  # round 6 matched held-out panel
PITCH = 25.
T = 40.
BRIGHT = 60000
HS = 6.62607015e-34 * 299792458 / 1540e-9 * 1e12
ETA = .121
CAP = 100.
CAPS = [64, 128, 256, 516]
PARAM = dict(pitch_GHz=PITCH, period_ps=T, frame_ps=1000, signal_photons_per_unit=BRIGHT,
             signal_wavelength_nm=1540, amp_net_efficiency=ETA, gain_cap_db=20,
             amp_spontaneous_photons_per_G_minus_one=1.58, tree_loss_db_per_level=.15,
             extra_path_loss_db=.4, Vpi=2., C_fF_per_control=10., assumed_DAC_fJ_per_update=1.,
             assumed_incoming_fJ_per_real_weight=1., native_seed=SEED)
OUT = HERE / 'measurements.json'


def operands(seed, n, b, case):
    rng = np.random.default_rng(np.random.SeedSequence([seed,n]))
    w,v = rng.normal(size=(2,n,n))/np.sqrt(n)
    x = rng.uniform(-np.sqrt(3),np.sqrt(3),(b,n))
    if case != 'signed':
        x = (x + 1j*rng.uniform(-np.sqrt(3),np.sqrt(3),(b,n)))/np.sqrt(2)
    if case=='null':
        x -= (x@w[0])[:,None]*w[0]/(w[0]@w[0])
    if case=='weak_direction':
        x[0]=np.sqrt(n)*np.linalg.svd(w)[2][-1]*(1+1j)/np.sqrt(2)
    return w,v,x


def leaves_to_angles(leaves):
    """Real splitter tree. The left port is cos(theta) and the right port sin(theta)."""
    levels=[]
    while leaves.shape[1]>1:
        left,right=leaves[:,::2],leaves[:,1::2]
        levels.append(np.arctan2(right,left))
        leaves=np.hypot(left,right)
    return np.concatenate(levels[::-1],axis=1)


def angles_to_leaves(theta):
    x=np.ones((len(theta),1))
    p=0
    while p<theta.shape[1]:
        nodes=x.shape[1]
        a=theta[:,p:p+nodes]
        x=np.stack((x*np.cos(a),x*np.sin(a)),axis=-1).reshape(len(theta),2*nodes)
        p+=nodes
    return x


def compile_controls(w, samples, policy):
    n=len(w)
    bins=np.arange(n)-n//2
    f=np.exp(2j*np.pi*np.arange(n)[:,None]*bins/n)/np.sqrt(n)
    # All points t=u+j*T/n, for each fractional offset u independently.
    u=(np.arange(samples)+.5)/(samples*n)
    offsets=np.exp(2j*np.pi*u[:,None]*bins)
    mats=(f[None,:,:]*offsets[:,None,:])@w@(f[None,:,:]*offsets[:,None,:]).conj().transpose(0,2,1)
    h=abs(mats)
    if policy=='balanced':
        left,s,right=np.linalg.svd(h+max(h.max(),1.)*1e-10,full_matrices=False)
        rho=s[:,0]; alpha=max(1.,max(rho))
        l=abs(left[:,:,0]); r=abs(right[:,0,:])
        a=np.sqrt(h*l[:,:,None]/np.maximum(r[:,None,:]*rho[:,None,None],1e-30))
        b=np.sqrt(h*r[:,None,:]/np.maximum(l[:,:,None]*rho[:,None,None],1e-30))*rho[:,None,None]/alpha
    else:
        alpha=max(1.,np.sqrt(n)*np.linalg.norm(h,axis=2).max())
        a=np.full_like(h,1/np.sqrt(n))
        b=h*np.sqrt(n)/alpha
    leaves=2*n
    ain=np.zeros((n,samples,leaves)); bout=np.zeros_like(ain); phase=np.zeros_like(ain)
    for i in range(n):
        for j in range(n):
            d=n-1+i-j
            ain[j,:,d]=a[:,i,j]
            bout[i,:,d]=b[:,i,j]
            phase[i,:,d]=np.angle(mats[:,i,j])
    ain=ain.reshape(-1,leaves);bout=bout.reshape(-1,leaves)
    phase=phase.reshape(-1,leaves)
    # Last physical port in each tree goes to a dump; it also parks the guard.
    for bank in (ain,bout):
        remaining=1-(bank*bank).sum(axis=1)
        assert remaining.min()>-1e-10
        bank[:,-1]=np.sqrt(np.maximum(0,remaining))
    for d in range(leaves-1):
        nz=np.nonzero(bout[:,d]>1e-12)[0]
        if len(nz):
            ph=np.unwrap(phase[nz,d])
            phase[:,d]=np.interp(np.arange(len(phase)),nz,ph)
    # 2pi offsets per modulator are free; no time-local modulo operation.
    phase-=2*np.pi*np.round(np.mean(phase,axis=0)/(2*np.pi))
    return alpha,np.column_stack((leaves_to_angles(ain),leaves_to_angles(bout),phase[:,:-1]))


def drive(w, samples, oversample, policy, bw, loss, bits, preemphasis, vmax):
    n=len(w); L=2*n; ch=L-1
    alpha,cmd=compile_controls(w,samples,policy)
    parked=np.zeros((1,L));parked[0,-1]=1.
    rest=np.r_[leaves_to_angles(parked)[0],leaves_to_angles(parked)[0],np.zeros(ch)]
    # Guard: preload first controls one period early, hold final until one period later.
    # Tree edges must steer any early/late data to dump: guard uses parked angles.
    # Phase alone can be prepositioned while the output tree is parked.
    guard=np.broadcast_to(rest,(len(cmd)*3,len(rest))).copy()
    before=guard.copy();after=guard.copy()
    before[-len(cmd):,2*ch:]=cmd[0,2*ch:];after[:len(cmd),2*ch:]=cmd[-1,2*ch:]
    commands=np.concatenate((before,cmd,after))
    dt=T/(samples*n)
    decay=np.exp(-2*np.pi*bw*dt/1000) if bw else 0.
    volts=np.r_[np.full(2*ch,4/np.pi),np.full(ch,2/np.pi)]
    if preemphasis:
        # Exact inverse of the sampled RC recursion on midpoint-interpolated edges.
        edges=np.concatenate((rest[None,:],(commands[1:]+commands[:-1])/2,rest[None,:]))
        commands=(edges[1:]-decay*edges[:-1])/(1-decay)
    rail=commands*volts
    unclipped=float(np.max(abs(rail)))
    clipped=int(np.count_nonzero(abs(rail)>vmax))
    rail=np.clip(rail,-vmax,vmax)
    if bits:
        step=vmax/(2**(bits-1)-1)
        rail=np.round(rail/step)*step
    commands=rail/volts
    prev=lfilter([1-decay],[1,-decay],commands-rest,axis=0)+rest
    at_start=np.vstack((rest,prev[:-1]))
    dv=(commands-at_start)*np.r_[np.full(2*ch,4/np.pi),np.full(ch,2/np.pi)]
    switching=.5*10.*(1-decay**2)*np.sum(dv**2) # fJ over whole instruction
    fine=np.arange(oversample)+.5
    subdecay=decay**(fine/oversample)
    actual=(commands[:,None,:]+(at_start-commands)[:,None,:]*subdecay[None,:,None]).reshape(-1,3*ch)
    aa=angles_to_leaves(actual[:,:ch])[:,:-1]
    bb=angles_to_leaves(actual[:,ch:2*ch])[:,:-1]*np.exp(1j*actual[:,2*ch:])
    power_loss=10**(-(2*np.log2(L)*loss+.4)/10)
    # Rate counts physical updates within the active aperture plus three boundary loads.
    updates=(len(cmd)+10)*3*ch
    return dict(a=aa,b=bb,n=n,s=samples*oversample,alpha=float(alpha),
                gain=min(CAP,max(1.,alpha**2/power_loss)),requested=alpha**2/power_loss,loss=power_loss,
                switching_pj=float(switching/1000),dac_pj=updates/1000,updates=updates,
                clipped=clipped,peak_unclipped=unclipped,max_phase_voltage=float(np.max(abs(commands[:,2*ch:]))*2/np.pi))


def shift(x,k):
    y=np.roll(x,k,axis=-1)
    if k>0:y[...,:k]=0
    if k<0:y[...,k:]=0
    return y


def basis(n,s):
    m=n*s
    return np.exp(2j*np.pi*(np.arange(n)-n//2)[:,None]*(np.arange(m)+.5)/m)


def propagate(p,x,rng,noise):
    n,s=p['n'],p['s']; m=n*s
    y=np.zeros_like(x)
    for d in range(2*n-1):
        y+=p['b'][:,d]*shift(p['a'][:,d]*x,(d-(n-1))*s)
    y*=np.sqrt(p['loss'])
    pre=np.sum(abs(y)**2)/m
    var=1.58*(p['gain']-1)/BRIGHT
    price=((p['gain']-1)*pre+var*len(x)*n)*BRIGHT*HS/ETA
    y*=np.sqrt(p['gain'])
    if noise:
        z=(rng.normal(size=(len(x),n))+1j*rng.normal(size=(len(x),n)))*np.sqrt(var/2)
        y[:,3*m:4*m]+=z@basis(n,s)
    return y,price


def measure(y,target,n,s):
    m=n*s; aperture=y[:,3*m:4*m]; waves=basis(n,s)
    teeth=aperture@waves.conj().T/m
    exact=target@waves
    denom=np.sum(abs(exact)**2)
    scale=np.vdot(exact,aperture)/denom
    err_in=np.sum(abs(aperture-exact)**2)
    outside=np.sum(abs(y[:,:3*m])**2)+np.sum(abs(y[:,4*m:])**2)
    spec=np.sum(abs(np.fft.fft(y,axis=1))**2,axis=0)
    freq=abs(np.fft.fftfreq(7*m,d=T/m))
    order=np.argsort(freq)
    bandwidth=2*freq[order[np.searchsorted(np.cumsum(spec[order]),.999*spec.sum())]]
    per_column=np.sqrt((np.sum(abs(aperture-exact)**2,axis=1)+np.sum(abs(y[:,:3*m])**2,axis=1)
                        +np.sum(abs(y[:,4*m:])**2,axis=1))/np.maximum(np.sum(abs(exact)**2,axis=1),1e-30))
    return dict(per_column_full_rms=per_column.tolist(),raw_sampled_spectral_bins=7*m, symmetric_99p9_energy_span_THz=float(bandwidth),
                energy_fraction_outside_6p5_THz=float(spec[freq>3.25].sum()/spec.sum()),full_packet_rms=float(np.sqrt((err_in+outside)/denom)),
                native_rms=float(np.linalg.norm(teeth-target)/np.linalg.norm(target)),
                I_abs=float(np.sqrt(np.mean((teeth-target).real**2))),
                Q_abs=float(np.sqrt(np.mean((teeth-target).imag**2))),
                projected_gain_db=float(20*np.log10(abs(scale))),
                projected_phase_rad=float(np.angle(scale)),
                off_window_energy_over_target=float(outside/denom),
                inside_non_native_energy_over_target=float(np.sum(abs(aperture-teeth@waves)**2)/denom),
                first_tooth_absolute_error=float(abs(teeth[0,0]-target[0,0])))


def run(seed,b,case,policy,samples,bw,n=16,oversample=2,noise=True,loss=.15,bits=9,preemphasis=False,vmax=12):
    w,v,x=operands(seed,n,b,case)
    rng=np.random.default_rng(np.random.SeedSequence([seed,b,1937]))
    s=samples*oversample;m=n*s
    y=np.zeros((b,7*m),complex);y[:,3*m:4*m]=x@basis(n,s)
    stages=[]
    target=x
    for matrix in (w,v):
        p=drive(matrix,samples,oversample,policy,bw,loss,bits,preemphasis,vmax)
        y,amp=propagate(p,y,rng,noise);target=target@matrix.T
        price=dict(EO_RC_pj=b*p['switching_pj'],DAC_update_pj=b*p['dac_pj'],
                   incoming_W_pj=.001*b*n*n, amplifier_pj=float(amp))
        stages.append(dict(**measure(y,target,n,s),raw_nominal_power_gain_db=float(-10*np.log10(p['requested'])),
                           applied_amplifier_db=float(10*np.log10(p['gain'])),alpha=p['alpha'],
                           peak_unclipped_drive_V=p['peak_unclipped'],clipped_drive_coordinates=p['clipped'],drive_updates_per_vector=p['updates'],peak_phase_voltage=p['max_phase_voltage'],
                           fresh_wall_pj=price,partial_fj_mac=1000*sum(price.values())/(b*n*n)))
    return dict(family='delay-bank Toeplitz sum',seed=seed,B=b,R=n,K=n,case=case,policy=policy,
        preemphasis=preemphasis,driver_rail_V=vmax,samples_per_delay=samples,grid_refinement=oversample,bandwidth_GHz=bw or 'instantaneous',bits=bits,
        noise=noise,pass_loss_db_per_tree_level=loss,useful_real_MACs_per_layer=n*n*b,
        native_complex_outputs_per_layer=n*b,independent_weight_values_per_layer=n*n,
        charged_fresh_weight_values_per_layer=b*n*n,installed_fixed_delay_arms_per_layer=2*n-1,
        illuminated_signal_arm_trajectories_per_packet=int(n*n), # distinct input-slot/output-slot routes
        physical_delay_arm_visits_per_batch=b*(2*n-1),nonlinear_guide_visits=0,
        useful_MACs_per_delay_arm_visit=n*n/(2*n-1),
        GMAC_s_per_installed_delay_arm_at_1Gvec_s=n*n/(2*n-1),
        installed_MZI_couplers_per_layer=2*(2*n-1),installed_phase_modulators_per_layer=2*n-1,
        optical_weight_pump_teeth=0,native_signal_teeth=n,native_span_THz=(n-1)*PITCH/1000,
        pump_caps_pass=CAPS,control_update_Tsample_s=samples*n/T,
        stages=stages,partial_fj_mac=np.mean([z['partial_fj_mac'] for z in stages]),
        precision_and_gain_pass=all(z['full_packet_rms']<=.1 and abs(z['projected_gain_db'])<=1 for z in stages))


def store(rows):
    OUT.write_text(json.dumps(dict(seed=SEED,settings=PARAM,rows=rows),indent=2,allow_nan=False)+'\n')


def finish(rows):
    archive=json.loads((HERE.parent/'round-0006'/'measurements.json').read_text())
    for r in archive['rows']:
        if r['seed'] not in (SEED,SEED+1):
            continue
        if r['family'] in ('grouped circular SFG','serial repeated-Hankel FWM') or (
                r['family']=='wrap' and r.get('role')=='lower-energy panel'):
            rows.append(dict(r,provenance='direct archive replay of saved result from round-0006/measurements.json; same signed W,V,X generator, 1 Gvector/s, 25 GHz pitch, 60000 photons/unit and 20 dB gain ceiling; separate partial rail assumptions'))
    for n in (16,64,128,256):
        # Phase-offset zero alone lower-bounds global necessary attenuation.
        f=np.exp(2j*np.pi*np.arange(n)[:,None]*(np.arange(n)-n//2)/n)/np.sqrt(n)
        for seed in range(SEED,SEED+3):
            w,_,_=operands(seed,n,1,'signed')
            h=abs(f@w@f.conj().T)
            alpha=np.linalg.svd(h,compute_uv=False)[0]
            loss_db=2*np.log2(2*n)*.15+.4
            db=20*np.log10(alpha)+loss_db
            rows.append(dict(family='algebraic necessary gain at one time offset',R=n,K=n,B=1,seed=seed,
                necessary_gain_at_least_db=db,cap_violated=bool(db>20),useful_MACs=n*n,
                reason='For any passive per-time splitter and combiner, abs(A)/alpha = abs(B) elementwise times abs(S) with row and column squared norms at most one; Cauchy-Schwarz bounds its spectral norm by one. Equality is possible at each offset via the leading singular vectors. Tested a single exact offset, before finite drive or load.',
                native_pitch_GHz=PITCH,native_span_THz=(n-1)*PITCH/1000,pump_teeth=0,
                native_signal_compatible_tooth_caps=[c for c in CAPS if c>=n],installed_delay_arms=2*n-1))
    algebra=[]
    for seed in range(SEED,SEED+3):
        n=16; w,_,_=operands(seed,n,1,'signed');s=12; m=n*s
        for policy in ('equal','balanced'):
            alpha,c=compile_controls(w,s,policy);a=angles_to_leaves(c[:,:2*n-1])
            b=angles_to_leaves(c[:,2*n-1:4*n-2])[:,:-1]*np.exp(1j*c[:,4*n-2:])
            waves=basis(n,s); output=np.zeros_like(waves)
            for d in range(2*n-1):
                output+=b[:,d]*shift(a[:,d]*waves,(d-n+1)*s)
            exact=w.T@waves
            error=float(np.linalg.norm(alpha*output-exact)/np.linalg.norm(exact))
            assert error<1e-10
            algebra.append(dict(seed=seed,policy=policy,full_native_basis_relative_complex_error=error))
    panel={}
    for policy,pre in [('equal',True),('balanced',True),('balanced',False)]:
        for b in (1,3):
            rr=[r for r in rows if r.get('role')=='fresh panel' and r['B']==b and r['policy']==policy and r['preemphasis']==pre]
            def stats(data):
                x=np.array(data); rng=np.random.default_rng(8791)
                ci=np.quantile(np.median(x[rng.integers(0,len(x),(4000,len(x)))],axis=1),[.025,.975])
                return dict(median=np.median(x),min=min(x),max=max(x),median_bootstrap_95=ci.tolist())
            panel[f'{policy}_pre{int(pre)}_B{b}']=dict(passes=sum(r['precision_and_gain_pass'] for r in rr),
                trials=len(rr),cascade_error=stats([r['stages'][1]['full_packet_rms'] for r in rr]),
                partial_fj_mac=stats([r['partial_fj_mac'] for r in rr]),
                requested_gain_db=stats([-r['stages'][0]['raw_nominal_power_gain_db'] for r in rr]))
    PARAM.update(algebraic_full_basis_checks=algebra,panel=panel,
      evidence='Conditional time-domain circuit calculation. The native signal is a 40 ps rectangular packet on a 25 GHz comb. Restoring amplifier acts on the entire signed complex waveform; only in-frame native-mode ASE is sampled. Both layers propagate the full seven-period window, with zero padding and true linear delays. Absolute optical carrier phase and static delay trimming are assumed known. No optical detection/writing between layers.',
      construction='For t=(j+u)T/N stack samples of a packet into a vector. Fourier evaluation F(u) is unitary, so A(u)=F(u) W F(u)* maps it to the desired output samples exactly. Fixed physical delay (N-1+i-j)T/N routes j to i after a common (N-1)T/N latency. Real nonnegative splitter/collector magnitudes and a leaf phase set each matrix element. Each arm multiplies a delayed optical field by a time mask; multiplication is convolution (Toeplitz) in optical frequency. The finite support uses 2N-1 delay arms and two 2N-leaf binary trees, each with one dummy port. Row and column data share hardware only in successive full frames.',
      compiler='For H=abs(A), singular triplet (l,rho,r) of H plus a tiny positive all-entries regularizer for empty or disconnected supports, splitter_ij=sqrt(Hij li/(rho rj)); collector_ij=exp(i arg Aij)*sqrt(Hij rj/(rho li))*rho/alpha. Alpha=max(1,max rho) across sampled offsets; unused optical norm goes to the dummy port. Equal split control uses 1/sqrt(N) on the N valid output paths per input slot and alpha=sqrt(N) max row two-norm. Both trees and phases reprogram each frame. W=0 or disconnected zero rows/columns allow arbitrary dark-port routing; the numerical stress panel is dense and nonzero. The physical data and output comb use a common carrier and ascending pitch. Fresh electronic compilation computes sampled unitary Fourier transforms and one dense singular triplet per offset for balanced, then magnitudes, phases and tree angles.',
      drive_model='Zero-order hold DAC and independent first-order voltage response on each phase and splitter drive. Splitter angle pi V/(2 Vpi), phase pi V/Vpi. Optional inverse RC command targets the midpoint-interpolated slot endpoints, clips at the voltage rail and rounds uniformly. Extrapolated per-electrode RC heating includes the programmed guard transitions. Flat drive and held guard states require no additional dynamic capacitor discharges; DAC charge assumes one active-frame conversion per control per sample plus ten boundary updates. DAC source code throughput and energy, especially at 12 bits, are assumptions. Peak command rail, response pole, and sample rate describe different constraints.',
      schedule='At 1 Gvector/s use one full bank per layer, one broadband amplifier and no nonlinear guide, optical weight pump, photodetector, LO or data writer. Two layers double installed parts. B independent columns use B 1-ns frames, no W/pulse reuse credit. The 2N-1 paths span zero to 2(N-1)T/N ps; each physical delay-arm assembly is visited once per packet, N^2 denotes time-bin itineraries. Each occupied optical trajectory meets two log2(2N)-deep trees and one phase shifter. GMAC/s per delay counts the full tree hardware separately. 1 ns frame utilization and group-delay trim are conditional.',
      spectrum='Continuous temporal modulation produces sidebands (no discrete nonlinear idler triplets); finite gating has no hard spectral cutoff. Grid bins and 99.9 percent power width are diagnostics for the emitted optical field, never MACs. The 64/128/256/516 limits on optical weight pumps are vacuous here; incoming and outgoing optical signal combs and electrical RF spectrum are separate. Only input carriers fit a hard nominal source window; gating creates tails.',
      uncertainty='Six independent Gaussian W,V pairs, paired across both B values and policies; B=1 uses the first signed input of B=3. Per-B complex circular Gaussian ASE realizations shared across variants, independent across seeds. Intervals bootstrap six pairs and exclude component uncertainty. Full-packet RMS includes in-frame nonnative components and temporal leakage relative to ideal V W X, no data-dependent refit. Weak-direction and null stresses include absolute quadrature errors.',
      energy='Each layer denominator R*K*B; cascade energy divided by 2*R*K*B. Numeric fresh W costs 1 fJ/value, all control updates and W delivery charged anew for every column. Data is an incident native optical port; optional external launch energy is sum |X|^2 times 60000*hnu/0.4. Signal restoration plus in-band ASE charged at 12.1 percent. No in-core coherent receiver/writer.',
      omitted='Dense compiler and memory traffic beyond incoming weights, DAC/driver bias, RF clock and distribution, electrical frequency-dependent loss, finite slew beyond one pole, actual Vpi/C versus frequency, amplitude/phase mismatch, thermal stabilization, coupler extinction, optical/amplifier dispersion, saturation, and out-of-band ASE. Carrier transit phase is coherently trimmed, no measured broadband chip. Quoted included loss and 1 fJ/DAC update are conditional. Partial electrical estimates across distinct families use their own evidence and rails.',
      archive_sources=['design/hankel-fourier-sum.md','archive/2026-11-25-mvm/notes/scattering_multipliers.md','results/multiplier-3h/semantic/hankel/proposal-031.json','agent-rounds/round-0006/probe.py','agent-rounds/round-0006/measurements.json'])
    PARAM['finding']='Balanced inverse-RC routing reduces first-layer gain and cascade error, but the six-pair B=1 panel misses 10% at its median. B=3 RMS pools columns and can mask a failing column. The 128-wide passive bank breaches the 20 dB cap before voltage response or noise.'
    store(rows)


if __name__=='__main__':
    rows=[]
    for policy in ('equal','balanced'):
        for bw in (0,100,800):
            for b in (1,3):
                rows.append(run(SEED,b,'signed',policy,8,bw))
            store(rows)
    for bw in (100,200,400,800):
        for rail in (6,12):
            rows.append(run(SEED,3,'signed','balanced',12,bw,oversample=4,preemphasis=True,vmax=rail))
    store(rows)
    for seed in range(SEED,SEED+6):
        for b in (1,3):
            for policy,pre in [('equal',True),('balanced',True),('balanced',False)]:
                row=run(seed,b,'signed',policy,24,200,oversample=3,bits=12,preemphasis=pre,vmax=15)
                row['role']='fresh panel'
                rows.append(row)
        store(rows)
    for case in ('iq','null','weak_direction'):
        for b in (1,3):
            rows.append(run(SEED,b,case,'balanced',24,200,oversample=4,bits=12,preemphasis=True,vmax=15))
    for samples,over,bw,pre,bits in [(1,8,100,True,9),(2,8,100,True,9),
            (24,8,200,True,12),(24,4,0,False,0),(32,4,0,False,0)]:
        r=run(SEED,3,'signed','balanced',samples,bw,oversample=over,bits=bits,
              preemphasis=pre,vmax=15,noise=bool(bw))
        r['role']='sampling and drive sensitivity'
        rows.append(r)
    store(rows)
    finish(rows)
    print('completed',len(rows))
