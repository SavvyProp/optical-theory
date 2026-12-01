"""Two selected row sums from a binary-superlattice SFG guide with finite walkoff."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = HERE / "measurements.json"
N, T, BRIGHT = 16, 40., 60_000
SEED = 9261126
HS = 6.62607015e-34 * 299792458 / 1540e-9 * 1e12
HP = HS * 1540/860
HI = HP + HS
SLOPE, TI, TO = .008, .8, .8
LO, SCALE = 20_000, 4.
CAPS = [64, 128, 256, 516]

def shift(field, phase):
    return np.fft.ifft(np.fft.fft(field, axis=-1)*phase, axis=-1)

def signs(pattern, z):
    return np.sign(np.cos(2*np.pi*z)) if pattern == 'dual' else np.ones_like(z)

@lru_cache(None)
def device(lanes, pattern, pump_delay, idler_delay, samples, steps, router='split'):
    # A three-period box with one active period. The two empty periods are guards.
    t = (np.arange(samples*3)+.5)*T/samples - T
    om = 2*np.pi*np.fft.fftfreq(t.size, d=T/samples)
    z = (np.arange(steps)+.5)/steps
    poling = signs(pattern,z)
    ks = np.arange(N)-N//2
    outs = np.array([0]) if lanes == 1 else np.array([-N//2,N//2])
    ps = np.arange(outs.min()-ks.max(),outs.max()-ks.min()+1)
    def basis(modes, delay):
        tt = t - delay
        return ((tt >= 0) & (tt < T))*np.exp(2j*np.pi*modes[:,None]*tt/T)
    sig, pump = basis(ks,0), basis(ps,0)
    # Delaying the LO envelope and carrier together fixes its phase convention.
    rx = basis(outs,idler_delay/2)
    aperture = abs(rx[0])
    read = rx.copy()
    delay_phase = np.exp(-1j*om*T/(2*N))
    arm = np.exp(2j*np.pi*(-N//2)/(2*N))*np.array([1.,-1.])
    if router=='delay':
        read = (rx+arm[:,None].conj()*shift(rx,delay_phase.conj()))/2
    H = np.zeros((lanes,N,len(ps)),complex)
    for zz,sg in zip(z,poling):
        pm = shift(pump,np.exp(-1j*om*pump_delay*zz))
        back = shift(read,np.exp(1j*om*idler_delay*(1-zz)))
        H += sg*(back.conj()[:,None,:]*sig[None,:,:])@pm.T/(samples*steps)
    H = H.reshape(lanes*N,-1)
    addr = (outs[:,None]-ks[None,:]-ps[0]).ravel()
    return dict(sig=sig,pump=pump,rx=read,ap=aperture,h=H,inv=np.linalg.pinv(H,rcond=1.e-6),
                router=router,arm=arm,delay_phase=delay_phase,om=om,pd=pump_delay,mid=z,
                addr=addr,z=poling,diag=H[np.arange(lanes*N),addr],
                ph=np.exp(-1j*om*pump_delay/(2*steps)),
                ih=np.exp(-1j*om*idler_delay/(2*steps)),samples=samples)

def program(w,d,mode,a):
    target = a*w.reshape(-1,len(d['addr']))
    if mode in ('joint','loaded'):
        c = target@d['inv'].T
        if mode=='loaded':
            for _ in range(4):
                delta=(target-tangent(c,d))@d['inv'].T
                # Trust region per row pair, constrain growth near pump rollover.
                c += delta*np.minimum(1.,.20*np.linalg.norm(c,axis=1)/
                           np.maximum(np.linalg.norm(delta,axis=1),1.e-20))[:,None]
        return c
    p = np.empty(target.shape,complex)
    if mode=='diagonal':
        p[:,d['addr']] = target/d['diag']
    else:
        p[:,d['addr']] = target
    return p

def tangent(c,d):
    # Differential operator about zero signal, exact two-mode rotation at each
    # longitudinal midpoint. Independent basis columns never share a data port.
    p0=np.fft.fft(c@d['pump'],axis=-1)
    s=np.broadcast_to(d['sig'],(len(c),*d['sig'].shape)).copy()
    i=np.zeros_like(s)
    for zz,sg in zip(d['mid'],d['z']):
        p=np.fft.ifft(p0*np.exp(-1j*d['om']*d['pd']*zz),axis=-1)[:,None,:]
        angle=abs(p)/len(d['z'])
        rot=np.cos(angle)
        sine=sg*p*np.sinc(angle/np.pi)/len(d['z'])
        i=shift(i,d['ih'])
        s,i=rot*s-sine.conj()*i,sine*s+rot*i
        i=shift(i,d['ih'])
    basis=i@d['rx'].conj().T/d['samples']
    return basis.transpose(0,2,1).reshape(len(c),-1)

def guide(x,c,d,pre_gain):
    # Dimensionless photon amplitudes. Each input is a full 40 ps field.
    groups, b = c.shape[0], x.shape[1]
    ds = np.sqrt(SLOPE*HP*BRIGHT*pre_gain*TI/groups)
    s = np.broadcast_to(ds*(x.T@d['sig']),(groups,b,d['sig'].shape[-1])).copy()
    p = np.broadcast_to((c@d['pump'])[:,None,:],s.shape).copy()
    i = np.zeros_like(s)
    sp0=np.sum(abs(s)**2,axis=-1)
    pp0=np.sum(abs(p)**2,axis=-1)
    h = len(d['z'])
    def rhs(s,p,i):
        return -p.conj()*i,-s.conj()*i,s*p
    for sg in d['z']:
        p = shift(p,d['ph'])
        i = shift(i,d['ih'])
        dz = sg/h
        u,v,w = rhs(s,p,i)
        u2,v2,w2 = rhs(s+.5*dz*u,p+.5*dz*v,i+.5*dz*w)
        u3,v3,w3 = rhs(s+.5*dz*u2,p+.5*dz*v2,i+.5*dz*w2)
        u4,v4,w4 = rhs(s+dz*u3,p+dz*v3,i+dz*w3)
        s += (dz/6)*(u+2*u2+2*u3+u4)
        p += (dz/6)*(v+2*v2+2*v3+v4)
        i += (dz/6)*(w+2*w2+2*w3+w4)
        p = shift(p,d['ph'])
        i = shift(i,d['ih'])
    conv = i/ds
    native = conv@d['rx'].conj().T/d['samples']
    power = np.sum(abs(conv)**2,axis=-1)/d['samples']
    if d['router']=='delay':
        delayed=shift(conv,d['delay_phase'])
        ports=(conv[:,:,None,:]+d['arm'][None,None,:,None]*delayed[:,:,None,:])/2
        gated=np.sum(abs(ports)**2*d['ap'],axis=-1)/d['samples']
    else:
        gated = np.sum(abs(conv)**2*d['ap'],axis=-1)[:,:,None]/d['samples']
    idler_energy=np.sum(abs(i)**2,axis=-1)
    balance=max(float(np.max(abs(np.sum(abs(f)**2,axis=-1)+idler_energy-ref)/np.maximum(ref,1.e-15)))
                for f,ref in [(s,sp0),(p,pp0)])
    guard=max(float(np.max((np.sum(abs(f[...,:d['samples']//4])**2,axis=-1)+
            np.sum(abs(f[...,-d['samples']//4:])**2,axis=-1))/np.maximum(np.sum(abs(f)**2,axis=-1),1.e-20))) for f in [s,p,i])
    return native,gated,power,balance,guard

def layer(w,x,d,mode,a,rng,noise,prog,pre_gain,amp_rng,sat_pj):
    lanes = len(d['rx'])
    groups = N//lanes
    c = prog
    incident=BRIGHT*np.sum(abs(x)**2,axis=0)*HS
    actual=np.full(x.shape[1],pre_gain)
    if sat_pj is not None:
        actual=np.clip(sat_pj/np.maximum(incident,1.e-15),1.,pre_gain)
    amp_pj=np.mean((actual-1)*(incident+1.58*N*HS))/.121
    x=x*np.sqrt(actual/pre_gain)
    if noise and pre_gain>1:
        x=x+np.sqrt(1.58*(actual-1)/(2*pre_gain*BRIGHT))*(amp_rng.normal(size=x.shape)+1j*amp_rng.normal(size=x.shape))
    y,power,full,balance,guard = guide(x,c,d,pre_gain)
    # Passive equal splitter to two *broadband* IQ receivers. Charge unused modes
    # in the finite-LO variance as well as the 3 dB two-row extraction split.
    rx_transfer=10**(-.45/10) if d['router']=='delay' else 1/lanes
    photons = BRIGHT*pre_gain*TI/groups*TO*rx_transfer
    raw = np.transpose(y,(0,2,1)).reshape(N,-1)/a
    var = (1+(photons*power+200)/LO)/(photons*a*a)
    if noise:
        draw = (rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))/np.sqrt(2)
        raw += np.transpose(np.sqrt(var)*draw,(0,2,1)).reshape(raw.shape)
    written = np.clip(raw.real,-SCALE,SCALE)+1j*np.clip(raw.imag,-SCALE,SCALE)
    return written,dict(delivered_pump_pj_per_column=float(np.sum(abs(c)**2)/SLOPE),
        selected_fraction_of_raw_idler=float(np.sum(abs(y)**2)/max(np.sum(full),1.e-25)),
        detected_photons_per_nominal_unit=float(photons*a*a),signal_preamplifier_wall_pj_per_column=float(amp_pj),
        max_manley_rowe_relative_residual=balance,outer_guard_energy_fraction=guard,
        minimum_realized_preamplifier_gain_db=float(10*np.log10(min(actual))),
        max_preamplifier_output_signal_pj=float(max(actual*incident)),
        nominal_raw_link_power_db=float(10*np.log10(photons*a*a/BRIGHT)),
        mean_receiver_variance=float(var.mean()),max_abs_pump_tap=float(np.max(abs(c))),
        weak_compiler_matrix_error=float(np.linalg.norm(c@d['h'].T/a-w.reshape(groups,-1))/np.linalg.norm(w)),
        clipped_quadratures=int(np.sum(abs(raw.real)>SCALE)+np.sum(abs(raw.imag)>SCALE)))

def metrics(y,t):
    diff=y-t
    g = np.vdot(t,y)/np.vdot(t,t).real
    return dict(rms=float(np.linalg.norm(diff)/np.linalg.norm(t)),gain_I=float(g.real),gain_Q=float(g.imag),
                loaded_db=float(20*np.log10(np.linalg.norm(y)/np.linalg.norm(t))),
                I_absolute_rms=float(np.sqrt(np.mean(diff.real**2))),Q_absolute_rms=float(np.sqrt(np.mean(diff.imag**2))))

def trial(seed,b,pattern,mode,case='signed',a=.22,pd=1.,idel=5.,samples=128,steps=16,noise=True,lanes=2,cal_pd=None,cal_idel=None,router='split',pre_gain=1.,sat_pj=None):
    rng=np.random.default_rng(seed)
    w,v = rng.normal(size=(2,N,N))/np.sqrt(N)
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),size=(3,N)).T[:,:b].astype(complex)
    if case=='IQ':
        x=(x+1j*rng.uniform(-np.sqrt(3),np.sqrt(3),size=(3,N)).T[:,:b])/np.sqrt(2)
    if case=='null':
        x-= w[0,:,None]*(w[0]@x)[None,:]/np.sum(w[0]**2)
    if case=='aligned':
        x[:,0]=np.sign(w[0])
    d=device(lanes,pattern,pd,idel,samples,steps,router)
    factory=device(lanes,pattern,pd if cal_pd is None else cal_pd,idel if cal_idel is None else cal_idel,samples,steps,router)
    nr=np.random.default_rng(seed+9342)
    ar=np.random.default_rng(seed+7112)
    def apply(mat,field):
        if mode=='equal_power_uniform':
            dual=device(lanes,'dual',pd,idel,samples,steps,router)
            limits=np.linalg.norm(program(mat,dual,'joint',a),axis=1)
            u,s,vh=np.linalg.svd(factory['h'],full_matrices=False)
            drives=[]
            for target,limit in zip(a*mat.reshape(-1,len(s)),limits):
                projected=u.conj().T@target
                lo,hi=0.,1.
                for _ in range(55):
                    lam=(lo+hi)/2
                    coeff=s*projected/(s*s+lam)
                    if np.linalg.norm(coeff)>limit:
                        lo=lam
                    else:
                        hi=lam
                drives.append(vh.conj().T@(s*projected/(s*s+hi)))
            c=np.asarray(drives)
        else:
            c=program(mat,factory,mode,a)
        return layer(mat,field,d,mode,a,nr,noise,c,pre_gain,ar,sat_pj)
    y,first=apply(w,x)
    z,second=apply(v,y)
    tar=w@x
    energy=(first['delivered_pump_pj_per_column']+second['delivered_pump_pj_per_column'])/2
    rails = dict(cold_pump=1000*energy/.25/N**2,incoming_W=1.,pump_IQ_DAC=2.,
        native_IQ_carriers=2*SCALE**2*BRIGHT*HS/(.4*.8)*1000/N,
        IQ_drives=2*60/N,IQ_balanced_receivers=2*120/N,receiver_LO=LO*HI/.25*1000/N,
        phase_and_clock_allowance=5*1000/N**2,preamp=500*(first['signal_preamplifier_wall_pj_per_column']+
        second['signal_preamplifier_wall_pj_per_column'])/N**2)
    return dict(kind='simulation',seed=seed,B=b,R=N,K=N,router=router,walkoff_ps=[0,pd,idel],calibrated_walkoff_ps=[0,
        pd if cal_pd is None else cal_pd,idel if cal_idel is None else cal_idel],
        bins_per_period=samples,steps=steps,lanes=lanes,poling=pattern,compiler=mode,case=case,
        requested_field_slope=a,pre_gain_power=pre_gain,saturation_cap_pJ=sat_pj,sampled_noise=noise,first=first,second=second,first_field=metrics(y,tar),
        cascade=metrics(z,v@tar),first_row_absolute_rms=float(np.sqrt(np.mean(abs(y[0]-tar[0])**2))),
        fresh_fj_per_useful_MAC=sum(rails.values()),average_two_layers_fj_MAC_by_rail=rails,
        useful_MACs_per_layer=N*N*b,distinct_W_per_layer=N*N,cold_real_W_loaded_per_layer=N*N*b,
        native_outputs_per_layer=N*b,guide_visits_per_layer=N//lanes*b,useful_MACs_per_visit=N*lanes,
        installed_guides_per_layer=N//lanes,unrolled_GMAC_s_per_guide=N*lanes,
        occupied_pump_teeth=N*lanes,pump_span_THz=(lanes*N-1)*.025,pump_caps_passing=[c for c in CAPS if N*lanes<=c],
        first_order_pairs_per_visit=N*N*lanes,first_order_raw_idler_centres=N*(lanes+1)-1,
        raw_idler_span_THz=(N*(lanes+1)-2)*.025,selected_idlers_per_visit=lanes,
        weak_map_condition=float(np.linalg.cond(d['h'])),weak_smallest_singular_value=float(np.linalg.svd(d['h'],compute_uv=False)[-1]))

def controls():
    path='results/native-width-comparison/round-001/scaling.json'
    arch=json.loads((ROOT/path).read_text())
    e=next(v for v in arch['widths'] if v['width']==N)
    rows=[]
    for family,l,r in [('balanced serial repeated Hankel FWM',e['serial_fwm_balanced'],e['serial_fwm_balanced']['resources']),
                       ('grouped circular SFG',e['sfg_grouped']['1'],e['sfg_grouped_resources'])]:
        for b in (1,3):
            rows.append(dict(kind='archived analytical control',family=family,source=path,B=b,R=N,K=N,
                pitch_GHz=25,photons_per_unit=BRIGHT,fresh_pump_plus_gain_fj_MAC=l['electrical_fj_mac'],
                gain_assumptions=l,resources=r,useful_MACs_per_layer=N*N*b,guide_visits=b*r['total_guide_visits'],
                native_outputs=N*b,loaded_cascade_RMS=None))
    return rows

SETTINGS=dict(seed=SEED,pitch_GHz=25,packet_ps=T,frame_ps=1000,native_photons_per_unit=BRIGHT,
    pump_slope_rad2_per_pJ=SLOPE,pump_nm=860,signal_nm=1540,efficiencies=dict(pump=.25,data_route=TI,extract=TO,
    native_writer=.4*.8),heterodyne_LO_detected_photons=LO,writer_quadrature_clip=SCALE,
    evidence='Conditional finite-packet three-wave calculation and IQ receiver/writer energy allowances. No measured hardware.')
SETTINGS.update(
    construction='Two independent R=2 by K=16 projections per single-pass guide. For data k=-8..7 and selected idlers o=-8,+8, program 32 contiguous pump addresses o-k at 25 GHz. Binary effective nonlinearity alternates +,-,+ over 1/4,1/2,1/4 of the length, superposed on carrier QPM. With 5 ps integrated idler slip these two idlers accumulate opposite one-cycle longitudinal phases; the first Fourier harmonics of the binary envelope couple both. Fixed geometry per guide. Each external column arrives in its own 1 ns frame; fresh pump light and control loading on every frame, with no resident-weight discount.',
    compiler='Build the 32 by 32 complex weak Born response H[(idler,input),pump] by midpoint integration with actual packet envelopes, relative delays, binary signs and detector windows. W determines 32 complex pump amplitudes per pair by H pseudoinverse times vec(W_pair)*a. Diagonal ablation uses only unique nominal three-wave addresses; raw uses aW directly. Loaded alternative applies four trust-limited W-only residual corrections with exact small-signal signal-idler rotations under the finite pump. No output gain fitted to test X or W2W1X.',
    physics='Zero outside a single 40 ps rectangle, FFT transport on a padded 120 ps box, signal frame, 1 ps relative pump transit slip and 5 ps relative idler slip (unless varied). Split-step signed three-wave RK4 includes signal/pump depletion, idler backconversion, unwanted sums and sidebands. Manley-Rowe invariants and outer guard are diagnostics. Flat residual QPM at the central carriers, remaining group-velocity dispersion, scattering, optical loss within the guide, other nonlinear triplets and source phase noise are unmeasured.',
    terminal='Equal-split ablation halves photon flux to each heterodyne receiver. Revised router is a passive complementary two-port interferometer, actual 1.25 ps differential delay, phase bias -pi/2, 0.45 dB excess loss. Its delayed entire idler including spill enters each receiver. One normalized rectangular gate of length 40 ps per output, centered at idler slip/2. Broadband total gated idler power enters finite-LO noise. Coherent IQ measurement and IQ writer use both quadratures; clips each at +/-4. Every emitted native IQ tooth including noise and clipping feeds an independent second matrix. Ideal synchronized native writer emits the 40 ps rectangular basis. This is optical-electrical-optical regeneration.',
    preamp='Optional phase-insensitive gain in 16 native temporal-frequency modes ahead of 80% routing and eight-way fanout; output mean light and 1.58*(G-1) excess photons/mode charged at 12.1% net added-light efficiency. White circular noise in these modes and complex heterodyne shot+electronics noise are independently drawn per layer. 18.06 dB nominal preamp and 16 pJ ceiling per signal packet for the selected panel. Saturation uses a lumped hard energy ceiling per packet. Real saturation dynamics, excess ASE bandwidth and pump/source coherence unverified.',
    budget='Fresh wall rails per layer averaged over two independent supplied W matrices; denominator 2*16*16*B for two-layer batch. Numerical W charged 1 fJ per incoming real coefficient, 1 fJ per DAC on both I and Q of every complex pump coefficient; 25% net cold optical pump efficiency includes shaping and distribution. Shaped source energy proportional to squared taps. Preamplifier power separately charged. Native writer spends two quadrature carriers at +/-4 full scale, .32 net efficiency and 60 fJ drive per quadrature. 120 fJ per balanced IQ branch, LO 20k detected photons per complex coordinate at 25% efficiency, clock allocation 5 mW per layer at one Gcolumn/s. Preencoded external input; an optional stand-alone native writer adds the native IQ carrier and drive rails once to the whole cascade. Compiler arithmetic, actual memory and DAC overheads beyond allowances, line locking, shaper static bias, pump pedestal, actual preamp idle bias, phase/clock excess and frequency distribution unpriced.',
    parts='Per layer 8 three-section effective-poling guides unrolled in parallel (one physical guide per row pair); one 1:8 fanout and native preamplifier, 8 broadband pump/signal combiners and idler extractors, 8 programmable 32-line complex pump banks (256 complex addresses loaded per vector), 8 two-port delay routers, 16 phase-referenced IQ receivers, 32 balanced detector pairs, 16 complex holds and native IQ encoders, one carrier comb/mux. One Gcolumn/s requires 256 G real incoming weights/s and 512 G scalar pump controls/s. B=3 uses 3 ns, 768 useful MACs and 24 visits per layer. Single-row control doubles the guides, halves lines per bank and removes delay routers, preserving 16 receivers. Two physical layers double installed counts.',
    spectrum='Native 16 teeth span 0.375 THz. Each two-row guide uses 32 distinct occupied pump teeth spanning 0.775 THz (+/- full-scale electrical modulation is not an extra tooth); repeated banks reuse these carrier indices. First-order raw idler has 47 distinct centers over 1.150 THz from 512 pump-signal pairs. Only two complex centers carry designated sums, 32 independent useful real MACs. Finite-envelope sidelobes and higher-order products extend beyond first-order center spans. Source 6.5 THz; discrete pump ceilings 64,128,256,516.',
    controls='Same 16-wide, 25 GHz, 40 ps finite-packet single-output control uses one uniformly poled guide per row and one central idler. At matched detected brightness a_single=a_pair*sqrt(2*10^(-0.45/10)). Both fresh designs have the same regenerative interface, ledger and scheduled rate. Archived serial Hankel and grouped SFG share external width, pitch, brightness, nominal gain and vector rate; their analytical energy ledgers omit IQ IO and weight ingress and provide no arbitrary-W measured two-layer precision.',
    sources=['archive/2026-11-25-mvm/notes/two_output_mvm.py','design/multirow-energy.md','archive/2026-11-25-mvm/notes/hankel_product_dfg.py','results/multiplier-3h/semantic/sfg/008-simultaneous-separated-sfg-bands.json','results/multiplier-3h/semantic/sfg/010-dispersive-spectrum-and-hard-matrices.json','results/multiplier-3h/semantic/sfg/packed-adaptive-summary.json','results/multiplier-3h/agent-rounds/round-0008/measurements.json','results/native-width-comparison/round-001/scaling.json'],
    prior='The width-32 packed search reported 13.11 fresh fJ/MAC and 9.03% pair RMS for four lanes and 128 teeth on a different ledger. Round 8 saved five calibrated bare-translator B=1 matrix pairs with median 7.00% RMS and mean 17580 fJ/MAC. Neither is treated as a matched comparison. The present guide changes the longitudinal phase-matching function and directly measures two independent output rows.',
    uncertainty='Each panel uses twelve independently drawn dense Gaussian W1,W2 pairs with entry SD=1/sqrt(16), no row normalization. B=1 is the first column of B=3, the remaining columns have independent draws. One sampled optical/receiver noise realization per matrix and B. Ranges include matrix, vector and noise variation, not physical-confidence bounds.')

def save(rows):
    summary={}
    for role in sorted({r.get('role','') for r in rows if r.get('panel')}):
        for b in (1,3):
            panel=[r for r in rows if r.get('role')==role and r['B']==b and r.get('panel')]
            if not panel:
                continue
            def stats(vals):
                return np.quantile(vals,[0,.5,1]).tolist()
            summary[f'{role} B={b}']=dict(matrix_pairs=len(panel),
                first_rms_min_median_max=stats([r['first_field']['rms'] for r in panel]),
                cascade_rms_min_median_max=stats([r['cascade']['rms'] for r in panel]),
                fresh_fj_MAC_min_median_max=stats([r['fresh_fj_per_useful_MAC'] for r in panel]),
                first_loaded_db_min_median_max=stats([r['first_field']['loaded_db'] for r in panel]),
                both_under_10pct=sum(max(r['first_field']['rms'],r['cascade']['rms'])<=.1 for r in panel))
    finding='Finite walkoff makes the uniform guide nearly dark at the two chosen idlers. The opposite first harmonics of the binary poling plus complex pump precompensation recover both row projections. The matched single-output comparator and the finite saturated, noise-sampled panels quantify the cost of doubling useful MACs per guide.'
    OUT.write_text(json.dumps(dict(seed=SEED,settings=SETTINGS,summary=summary,finding=finding,rows=rows),indent=1,allow_nan=False)+'\n')

def main():
    rows=controls()
    def record(role,seed,b,pat,mode,panel=False,**opts):
        r=trial(seed,b,pat,mode,**opts)
        r.update(role=role,panel=panel)
        rows.append(r)
    for pat,mode in [('uniform','raw'),('dual','raw'),('dual','diagonal'),('dual','joint')]:
        record('initial deterministic pilot',SEED,1,pat,mode,noise=False)
    save(rows)
    pair=dict(a=.05,pre_gain=64.,router='delay',sat_pj=16.)
    single=dict(a=.05*np.sqrt(2*10**(-.45/10)),pre_gain=64.,router='split',sat_pj=16.,lanes=1)
    for seed in range(SEED+1,SEED+13):
        for b in (1,3):
            record('dual selected',seed,b,'dual','joint',panel=True,**pair)
            record('single matched photons',seed,b,'uniform','joint',panel=True,**single)
            record('dual no preamp',seed,b,'dual','joint',panel=True,a=.22,router='delay')
            record('dual diagonal',seed,b,'dual','diagonal',panel=True,**pair)
        save(rows)
    for case in ('IQ','null','aligned'):
        for seed in (SEED+21,SEED+22,SEED+23):
            for b in (1,3):
                record('stress '+case,seed,b,'dual','joint',case=case,**pair)
    for args in (dict(router='split'),dict(sat_pj=4.),dict(sat_pj=8.),dict(sat_pj=None),
                 dict(idel=5.25,cal_idel=5.),dict(idel=5.6,cal_idel=5.),
                 dict(pd=1.4,cal_pd=1.),dict(a=.035),dict(a=.07),
                 dict(pre_gain=1.,a=.40),dict(pre_gain=16.,a=.1)):
        record('same-IQ-input sensitivity',SEED,3,'dual','joint',case='IQ',**(pair|args))
    for seed in [SEED,SEED+5]:
        for samples,steps in [(128,16),(256,32),(512,64)]:
            record('grid refinement',seed,3,'dual','joint',case='IQ',samples=samples,steps=steps,**pair)
    for comp in ('joint','loaded'):
        record('nonlinear compiler ablation',SEED,3,'dual',comp,case='IQ',a=.22,router='delay')
    for seed in (SEED,SEED+1,SEED+2):
        for pat,mode in [('uniform','equal_power_uniform'),('dual','joint')]:
            record('matched per-guide pump energy',seed,3,pat,mode,case='IQ',**pair)
    SETTINGS['equal_power_uniform']='Uniform central QPM guide with the same two idlers, delay router, gain and noise. For each row pair use the constrained least-squares weak complex pump solution, with the squared-norm limit set by the corresponding poled-guide cold pump. Both use W only. The stale-calibration delay tests keep the pump compiler at nominal delays while allowing detector gate centering to follow the actual idler delay.'
    save(rows)
    print(len(rows),'rows written',flush=True)

if __name__=='__main__':
    main()
