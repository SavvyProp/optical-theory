"""Finite 40 ps packet, reciprocal two-colour translators, common-carrier spatial mesh."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = HERE / "measurements.json"
SEED = 820261126
T = 40.0
BRIGHT = 60000
HP = 6.62607015e-34 * 299792458 / 1555e-9 * 1e12
HS = HP * 1555 / 1540
SLOPE = .032
THETA = 1.06
CAP = 100.
CAPS = [64, 128, 256, 516]


@lru_cache(None)
def sorter_parts(n, m, edge):
    assert m % n == 0
    t = (np.arange(m) + .5) * T/m
    parts = []
    for d in range(n):
        shift = d*m//n
        tau = d*T/n
        mask = np.ones(m)
        if d and edge:
            # Head and tail switches reset in the idle guard. Each has a
            # half-power crossing at its internal decision boundary.
            def switch(distance):
                return np.sin(np.pi/2*np.clip(.5 + distance/edge, 0, 1))
            mask = switch(abs(t-tau))*switch(abs((t-tau)%T-(T-tau)))
        parts.append((shift, mask))
    return parts


def sort_port(x, n, edge):
    # One splitter and one N-port Fourier hybrid. Retain every branch.
    arms = np.stack([np.roll(x,k,axis=-1)*mask for k,mask in
                     sorter_parts(n,x.shape[-1],edge)], axis=1)
    return np.fft.ifft(arms,axis=1)


def combine(z, edge):
    n = z.shape[1]
    arms = np.fft.fft(z,axis=1)/n
    return sum(np.roll(arms[:,d]*mask,-k,axis=-1) for d,(k,mask)
               in enumerate(sorter_parts(n,z.shape[-1],edge)))


def quant(x, bits):
    if not bits:
        return x
    step = 2*np.pi/(2**bits-1)
    return np.round(x/step)*step


def orthogonal(u, bits):
    """Adjacent QR rotations in a 2N-3 layer wavefront, including signed pivots."""
    a = u.copy()
    n = len(u)
    rotations = []
    for tick in range(2*n-3):
        for j in range(n-1):
            i = n-1+2*j-tick
            if not j < i < n:
                continue
            theta = np.arctan2(-a[i,j],a[i-1,j])
            c,s = np.cos(theta),np.sin(theta)
            top,bot = a[[i-1,i]]
            a[i-1],a[i] = c*top-s*bot,s*top+c*bot
            rotations.append((i,theta))
    out = np.diag(np.sign(np.diag(a)))
    for i,theta in reversed(rotations):
        theta = -quant(theta,bits)
        c,s = np.cos(theta),np.sin(theta)
        top,bot = out[[i-1,i]]
        out[i-1],out[i] = c*top-s*bot,s*top+c*bot
    return out,np.asarray([t for _,t in rotations])


def mesh(w,bits):
    u,s,vt = np.linalg.svd(w)
    alpha = max(1.,s[0])
    u,la = orthogonal(u,bits)
    v,ra = orthogonal(vt.T,bits)
    angle = np.arccos(np.clip(s/alpha,0,1))
    mat = (u*np.cos(quant(angle,bits)))@v.T
    # Two-pi phase range, conservative reset-write-reset for every control
    # including the 2N diagonal parity switches (worst case pi each).
    pairs = np.r_[la,ra,angle]
    drive = (10.*np.sum((2./np.pi*quant(pairs,bits))**2) + 2*len(w)*10.*2**2)*.001
    return mat,alpha,drive


def pump_bank(n,m,rng,leak,mode,delay_error,theta):
    # Two unitary stages of unintended coherent nearest-port mixing. The
    # physical source has n equal-power frequency lines and n output ports.
    coupling = np.eye(n,dtype=complex)
    for parity in (0,1):
        for j in range(parity,n-1,2):
            c,s = np.cos(leak),np.sin(leak)
            v = 1j*np.exp(1j*rng.uniform(-np.pi,np.pi))*s
            a,b = coupling[[j,j+1]]
            coupling[j],coupling[j+1] = c*a+v*b,-v.conjugate()*a+c*b
    t = np.arange(m)/m
    k = np.arange(n)
    wave = np.exp(-2j*np.pi*k[:,None]*t)
    p = coupling@wave
    if mode in ('cold','filled'):
        tau = .5+delay_error/T
        # Adjust centre phase to each assigned pump's frequency. The physical
        # delay filters each relative sideband as (1+exp(i 2pi delta tau))/2.
        rel = k[None,:]-k[:,None]
        after = (coupling*np.exp(2j*np.pi*rel*tau))@wave
        if mode == 'cold':
            after *= (t+.5/m >= tau)
        p = .5*(p+after)
    factor = 1. + (.5+delay_error/T if mode=='filled' else 0.)
    wall = n*theta**2/SLOPE*factor/.25
    # Separate amplitude-response metric, uses carrier demodulation before averaging.
    demod = p*wave.conj()
    dc = demod.mean(axis=-1)
    variance = np.sum(abs(demod-dc[:,None])**2)/m / np.sum(abs(dc)**2)
    return p,wall,variance,np.count_nonzero(abs(coupling)>1.e-14)


def convert(x,p,up,steps,theta):
    # a_high'=p*s, s'=-conj(p)*a_high, p'=-conj(s)*a_high.
    # A zero signal or high input lets us strip the two incident phases.
    # Signal, high, pump are photon-flux amplitudes in common units.
    g = np.sqrt(BRIGHT*HP*SLOPE)
    r = np.broadcast_to(abs(p)[None,:,:]*theta,x.shape).copy()
    v = abs(x)*g
    q,a = (v,np.zeros_like(v)) if up else (np.zeros_like(v),v)
    for _ in range(steps):
        h = 1./steps
        def deriv(r,q,a):
            return -q*a,-r*a,r*q
        r1,q1,a1 = deriv(r,q,a)
        r2,q2,a2 = deriv(r+h*r1/2,q+h*q1/2,a+h*a1/2)
        r3,q3,a3 = deriv(r+h*r2/2,q+h*q2/2,a+h*a2/2)
        r4,q4,a4 = deriv(r+h*r3,q+h*q3,a+h*a3)
        r += h*(r1+2*r2+2*r3+r4)/6
        q = q+h*(q1+2*q2+2*q3+q4)/6
        a = a+h*(a1+2*a2+2*a3+a4)/6
    invariant = np.max(abs(q*q+a*a-v*v))/(max(np.max(v*v),1.e-30))
    phase = np.divide(x,abs(x),out=np.zeros_like(x),where=abs(x)>0)
    phase_p = np.divide(p,abs(p),out=np.zeros_like(p),where=abs(p)>1.e-14)
    out = phase*(phase_p if up else phase_p.conj())*(a if up else -q)/g
    power = np.mean(abs(out)**2,axis=-1)
    frac = np.sum(power)/(max(np.sum(np.mean(abs(x)**2,axis=-1)),1.e-30))
    return out,frac,invariant


def operands(n,b,seed,case):
    rng = np.random.default_rng([seed,n])
    w,v = rng.normal(size=(2,n,n))/np.sqrt(n)
    x = rng.uniform(-np.sqrt(3),np.sqrt(3),size=(b,n))
    if case in ('IQ','null','crest'):
        x = (x+1j*rng.uniform(-np.sqrt(3),np.sqrt(3),size=x.shape))/np.sqrt(2)
    if case=='null':
        x -= (x@w[0])[:,None]*w[0]/(w[0]@w[0])
    if case=='crest':
        x[0] = np.sign(w[0])*(1+1j)/np.sqrt(2)
    return w,v,x


def measure(y,target,waves):
    coeff = y@waves.conj().T/y.shape[-1]
    ideal = target@waves
    den = np.linalg.norm(ideal)
    proj = np.vdot(ideal,y)/den**2
    dif = coeff-target
    return dict(packet_rms=float(np.linalg.norm(y-ideal)/den),
                per_column_packet_rms=(np.linalg.norm(y-ideal,axis=1)/np.linalg.norm(ideal,axis=1)).tolist(),
                native_rms=float(np.linalg.norm(dif)/np.linalg.norm(target)),
                I_abs_rms=float(np.mean(dif.real**2)**.5),Q_abs_rms=float(np.mean(dif.imag**2)**.5),
                phase_rad=float(np.angle(proj)),projected_gain_db=float(20*np.log10(abs(proj))),
                total_over_target_power_db=float(20*np.log10(np.linalg.norm(y)/den)),
                nonnative_power_over_target=float((np.linalg.norm(y-coeff@waves)/den)**2),
                first_row_abs_error=float(np.max(abs(dif[:,0]))))


def trial(seed,b,case,mode,n=16,m=256,steps=10,edge=.30,leak=.15,
          bits=10,delay_error=0.,slope=SLOPE,noise=True,theta=THETA,calibrated=False,
          hardware_seed=SEED,stale=False):
    w,v,x = operands(n,b,seed,case)
    waves = np.exp(2j*np.pi*np.arange(n)[:,None]*np.arange(m)/m)
    y = x@waves
    target = x
    rows = []
    for depth,matrix in enumerate((w,v)):
        high = sort_port(y,n,edge)
        # Reciprocal sorting networks each have one assumed excess loss.
        high *= 10**(-.65/20)
        pumps = [pump_bank(n,m,np.random.default_rng([hardware_seed,depth,j,n]),leak,
                           mode,delay_error,theta) for j in (0,1)]
        design = matrix
        if calibrated:
            # Diagonal spatial route for each source/destination pair. Its
            # native projection is a temporal inner product through BOTH pump
            # profiles. Choose one real coefficient per matrix entry to
            # minimize the complex residual while keeping a signed-real mesh.
            # Off-diagonal sorter errors and nonlinear loading stay in the test.
            response = sort_port(waves,n,edge)[np.arange(n),np.arange(n)]
            design_pumps = [pump_bank(n,m,np.random.default_rng([SEED,depth,j,n]),leak,
                            mode,delay_error,theta) for j in (0,1)] if stale else pumps
            kernels = [p[0]*theta*np.sinc(theta*abs(p[0])/np.pi) for p in design_pumps]
            overlap = (response*kernels[1]).conj()@(response*kernels[0]).T/m
            design = matrix*np.sin(theta)**2*overlap.real/np.maximum(abs(overlap)**2,1.e-20)
        mat,alpha,drive = mesh(design,bits)
        # slope sensitivities change the actual launch energy at fixed area.
        # g is proportional to sqrt(slope) in photon-normalised dynamics.
        sc = np.sqrt(slope/SLOPE)
        high,up,inv1 = convert(high*sc,pumps[0][0],True,steps,theta)
        high /= sc
        spec = np.fft.fft(high,axis=-1,norm='forward')
        side = float(1-np.sum(abs(spec[:,:,0])**2)/np.sum(abs(spec)**2))
        # Zero-padded continuous-packet spectrum, distinct from Fourier
        # series on the slot. All fractions are Nyquist-window estimates.
        packet_power = np.sum(abs(np.fft.fft(high,n=4*m,axis=-1))**2,axis=(0,1))
        freq = abs(np.fft.fftfreq(4*m,d=T/m))
        mesh_loss = .04*(4*n-5)+.20
        inside = (mat@high)*10**(-mesh_loss/20)
        low,down,inv2 = convert(inside*sc,pumps[1][0],False,steps,theta)
        pre = combine(low/sc,edge)*10**(-.65/20)
        # W-only terminal gain, fixed by nominal cold single-tone angle. Never
        # refitted to output samples, seeds, input columns, or imperfections.
        req = alpha**2*10**((1.30+mesh_loss)/10)/np.sin(theta)**4
        gain = min(CAP,req)
        amp_power = (gain-1)*np.mean(abs(pre)**2,axis=-1).sum()
        y = np.sqrt(gain)*pre
        var = 1.58*(gain-1)/BRIGHT
        # Flat in-band ASE over a larger set of Fourier modes than the data.
        # Keep all these modes through next sorter, mesh and converters.
        count = min(4*n,m)
        offset = np.arange(count)-count//2+n//2
        if noise:
            rng = np.random.default_rng([seed,depth,444])
            z = (rng.normal(size=(b,count,2))@np.array([1,1j]))*np.sqrt(var/2)
            zspec = np.zeros((b,m),complex)
            zspec[:,offset%m] = z
            y += np.fft.ifft(zspec,axis=-1,norm='forward')
        target = target@matrix.T
        rails = dict(fresh_pump_wall=b*sum(p[1] for p in pumps)/sc**2,
                     incoming_W=b*n*n*.001,
                     DAC=b*(n*n+2*n)*.001, mesh_capacitors=b*drive,
                     sorter_switches=b*2*4*(n-1)*.005,
                     amplifier=(amp_power+b*count*var)*BRIGHT*HS/.121)
        rows.append(dict(**measure(y,target,waves),
                recovery_requested_db=float(10*np.log10(req)),applied_db=float(10*np.log10(gain)),
                nominal_raw_gain_db=float(-10*np.log10(req)),common_carrier_conversion_up=up,
                common_carrier_skirt_fraction=side,total_conversion_down=down,
                finite_packet_common_rail_power_beyond_6p5_THz_fraction=float(packet_power[freq>3.25].sum()/packet_power.sum()),
                internal_band_sampled_nyquist_THz=m/(2*T),
                pump_parasitic_to_carrier_power=[p[2] for p in pumps],max_manley_rowe_signal_drift=max(inv1,inv2),
                wall_pj_for_B=rails,fj_mac=sum(rails.values())*1000/(n*n*b),
                first_order_pump_to_branch_tone_links_per_bank=int(pumps[0][3]),
                generated_up_offset_bins_above_1e_minus6_of_total=int(np.sum(np.sum(abs(spec)**2,axis=(0,1))>np.sum(abs(spec)**2)*1.e-6)),
                raw_common_rail_energy_outside_6p5_THz_fraction=float(np.sum(abs(spec[:,:,abs(np.fft.fftfreq(m)*m)*.025>3.25])**2)/np.sum(abs(spec)**2))))
    return dict(family='reciprocal common-carrier spatial mesh',mode=mode,seed=seed,n=n,B=b,case=case,
                useful_MACs_per_layer=n*n*b,incoming_independent_weights_per_layer=n*n,
                charged_fresh_weights_per_layer=b*n*n,outputs_per_layer=n*b,guide_visits_per_layer=2*n*b,
                installed_nonlinear_guides_per_layer=2*n,GMAC_s_per_installed_nonlinear_guide=n/2,
                useful_MAC_per_converter_visit=n/2,steps=steps,samples=m,edge_ps=edge,pump_coupler_angle=leak,
                bits=bits,delay_error_ps=delay_error,slope_rad2_per_pJ=slope,noise=noise,
                nominal_angle_rad=theta,calibrated_overlap=calibrated,hardware_seed=hardware_seed,
                stale_calibration=stale,stages=rows,
                two_layer_fresh_fj_mac=float(np.mean([q['fj_mac'] for q in rows])),
                pass_both=all(q['packet_rms']<=.10 and abs(q['projected_gain_db'])<=1 and q['recovery_requested_db']<=20 for q in rows),
                optional_external_input_launch_pJ=float(np.sum(abs(x)**2)*BRIGHT*HS/.40))


def controls(n):
    src = 'results/native-width-comparison/round-001/scaling.json'
    base = json.loads((ROOT/src).read_text())
    e = next(v for v in base['widths'] if v['width']==n)
    out = []
    for label,ledger,r in [('balanced serial repeated Hankel FWM',e['serial_fwm_balanced'],
                            e['serial_fwm_balanced']['resources']),
                           ('grouped circular SFG',e['sfg_grouped']['1'],e['sfg_grouped_resources'])]:
        for b in (1,3):
            out.append(dict(family=label,n=n,B=b,pitch_GHz=25.,useful_MACs_per_layer=n*n*b,
                outputs_per_layer=n*b,fresh_pump_plus_gain_fj_mac=ledger['electrical_fj_mac'],
                fresh_batch_wall_pj=b*ledger['electrical_pj_vector'],
                guide_visits_per_layer=b*r['total_guide_visits'],resources=r,archived_ledger=ledger,
                source=src,evidence='archived balanced analytical control, repeated cold per column; arbitrary-W noisy cascade unverified'))
    return out


SETTINGS = dict(seed=SEED,port='One 40 ps packet per 1 ns frame, positive-frequency complex amplitudes, 25 GHz pitch, native data around 1540 nm, 60k photons per unit modulus squared; optical input already supplied. Both optical quadratures propagate. Two physical layer banks. B columns in separate frames, new cold pump and full reload charged every frame.',
    compiler='Numerical signed W -> real SVD W=U Sigma V^T -> two adjacent-QR spatial meshes, signed pivot phases and singular-value attenuators. Simulated quantized angle matrices act independently on every fast-time sample at the sum carrier. W sets electronic mesh controls. Fixed optical pumps translate each routed j to common carrier using nu_p0-j*25GHz and back by reciprocal DFG. No weight-dependent optical pump. Sum carrier near 774 nm. Mesh loss includes padded equal-depth stages; bypass paths require equalization.',
    sorter='N-tap switched cyclic delay Fourier sorter and its adjoint. Every retained 40ps sample, including unwanted Fourier modes, enters the next layer. Wrong times/ports physically dumped by gates. Time-reversed complementary delays make the adjoint causal after fixed latency. Assumes timing/delay calibration. Truncated single-slot sinusoidal switch transitions and .65 dB fixed excess loss per sorter. Pump-only filter adds a 20 ps delayed copy per lane, with carrier phase trimmed. Filled variant launches pump 20 ps early; the 40 ps data sees two full copies. Cold variant launches at data arrival. Transmitted pump and all leakage propagate together.',
    device='Flat-QPM, equal velocities, photon-conserving local-in-time three-wave RK4 with pump depletion and reverse stimulated pump growth. Desired type-II triplet bands only; per-location branch evolution retains all co-propagating spectral products within the sampled grid. Image, harmonic and inter-polarization processes beyond these three bands, GVD, phase mismatch and walkoff excluded. Conditional device simulation, no measured components.',
    pricing='Hypothetical 0.032 rad^2/pJ for 40 ps per single-tone converter, cold 25% net electrical pump delivery, 12.1% gain efficiency, 20 dB ceiling. Both banks paid in full including incident filter energy, no recharge. Source couplers are unitary on N distinct pumped tones. Gain adds 1.58(G-1) photons per modeled noise mode, flat across 4N modes. Assumes amplifier rolls off outside that bandwidth for noise; deterministic fields retain flat gain. Fixed 10fF controls, 2 V per pi rotation, complete cold reset-write-reset CV^2, 1 fJ per control DAC and incoming real W, 5 fJ per timing transition. No in-core read/write of data; optional incident data generation separate. Exact incoming I/O electronic interface and byte transport, SVD/compile compute, static trim, switches beyond model, laser/amp bias, refrigeration if any, calibration, reference distribution, gain saturation and source extinction unpriced.',
    counts='For N=16 per layer: 16 up + 16 down conversion guides, two cyclic Fourier networks (each 16-arm splitter/combiner and a 16x16 hybrid, 15 switched-delay arms with two switches each, plus aperture/dump ports), 240 real mixing cells and 16 singular attenuators, 32 sign settings, one native amplifier. Filtered design adds 32 two-tap pump interferometers, and two N-port pump distributors per layer are required in all cases. Cost assumes common timing and 1G completed vectors/s, not 1G batches/s. R*K*B real MACs even for IQ stress. Each translator serves a boundary, arithmetic resides in the spatial mesh. In an ideal sorter each of 16 SFG translations and 16 inverse DFG translations yields one intended carrier per guide. With sorter leakage each of N input frequencies may meet each participating pump line in a lane. All-bin first-order up offsets -(N-1)..N-1 (31 teeth, 0.75 THz at 16), down offsets -(N-1)..2N-2 (46 teeth, 1.125 THz) before cascading, skirts and higher products; count distinct carrier positions separately from N^2 useful MACs. Rectangular envelopes have continuous sidelobes; packet Fourier coefficients and skirt fractions are within-slot diagnostics, not hard optical bandwidth limits.',
    teeth='Native external N lines and pump N distinct lines separately at 25 GHz, using same pump grid in two banks; N=16: each span .375 THz, passes 64/128/256/516 line caps and 6.5 THz per band. Finite pump modulation sidebands excluded from center-count cap. Spatial channels are physical parts, not additional distinct wavelengths.',
    limits='Up/down optical pump banks use independent, fixed, random phase errors in two sparse lossless mixing stages. No injected signal from other columns in a frame; all K input lines interfere simultaneously. Port isolation and passive mesh achromaticity are conditional. Covariances across repeated seeds are paired within each comparison. Dark row uses absolute units; gain and RMS have no fitted output scaling.',
    archive=['results/multiplier-3h/semantic/dfg-fwm/022.json','archive/2026-11-25-mvm/notes/hankel_product_dfg.py','design/spatial.md','results/multiplier-3h/agent-rounds/round-0006/measurements.json','results/multiplier-3h/agent-rounds/round-0007/probe.py','results/multiplier-3h/agent-rounds/round-0007/measurements.json','results/native-width-comparison/round-001/scaling.json'])


def save(rows):
    summary = {}
    for mode in ('bare','cold','filled','bare_calibrated','filled_calibrated','equal_energy_bare'):
        for b in (1,3):
            panel = [r for r in rows if r.get('role')=='panel' and
                     r['mode']+('_calibrated' if r['calibrated_overlap'] else '')==mode and r['B']==b]
            if mode=='equal_energy_bare':
                panel = [r for r in rows if r.get('role')=='equal pump energy control' and r['B']==b]
            if not panel:
                continue
            err = [r['stages'][1]['packet_rms'] for r in panel]
            cost = [r['two_layer_fresh_fj_mac'] for r in panel]
            summary[f'{mode}_B{b}'] = dict(matrix_pairs=len(panel),pass_both=sum(r['pass_both'] for r in panel),
                    cascade_rms_min_median_max=np.quantile(err,[0,.5,1]).tolist(),
                    mean_fresh_fj_mac=float(np.mean(cost)),min_max_fresh_fj_mac=[min(cost),max(cost)])
    data = dict(seed=SEED,settings=SETTINGS,summary=summary,rows=rows)
    if 'equal_energy_bare_B3' in summary:
        data['finding'] = ('Conditional fixed-frequency SFG/DFG input/output translators make W a spatial real mesh program. '
            'A 20 ps pump interferometer starves half the 40 ps packet unless prefilled. A real entrywise response correction '
            'using both banks needs no additional optical components. The equal-pump-energy bare comparison isolates the filter benefit; '
            'see the paired full-packet precision and charged fresh weights in summary. The cold converter energy dominates.')
    OUT.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')


def main():
    rows = controls(16)
    for mode in ('bare','cold','filled'):
        r = trial(SEED,1,'IQ',mode)
        r['role']='pilot'
        rows.append(r)
    save(rows)
    for seed in range(SEED+1,SEED+6):
        for b in (1,3):
            for mode in ('bare','cold','filled'):
                r = trial(seed,b,'signed',mode,m=512,steps=12)
                r['role']='panel'
                rows.append(r)
            for mode in ('bare','filled'):
                r = trial(seed,b,'signed',mode,calibrated=True,m=512,steps=12)
                r['role']='panel'
                rows.append(r)
            r = trial(seed,b,'signed','bare',calibrated=True,m=512,steps=12,theta=THETA*np.sqrt(1.5))
            r['role']='equal pump energy control'
            rows.append(r)
        save(rows)
    for case in ('IQ','null','crest'):
        for mode in ('bare','filled'):
            r = trial(SEED+9,3,case,mode)
            r['role']='complex and cancellation stress'
            rows.append(r)
    for changes in [dict(delay_error=.8),dict(delay_error=2.),dict(leak=.28),dict(edge=1.2),
                    dict(bits=7),dict(slope=.008),dict(theta=.70),dict(m=512,steps=20),
                    dict(m=1024,steps=24),dict(noise=False)]:
        r = trial(SEED,1,'IQ','filled',**changes)
        r['role']='paired sensitivity'
        rows.append(r)
    for case in ('IQ','null','crest'):
        for theta in (.70,.85,1.06):
            r = trial(SEED+9,3,case,'bare',calibrated=True,m=1024,steps=16,theta=theta)
            r['role']='calibrated bare pump stress'
            rows.append(r)
    for j in range(4):
        for mode in ('bare','filled'):
            r = trial(SEED+9,3,'IQ',mode,m=512,steps=16,calibrated=True,
                      hardware_seed=SEED+100+j,stale=True)
            r['role']='unseen pump phases at stale calibration'
            rows.append(r)
    for mode in ('bare','filled'):
        for seed,b in ((SEED+1,1),(SEED+3,3)):
            r = trial(seed,b,'signed',mode,m=1024,steps=24,calibrated=True)
            r['role']='calibrated panel refinement'
            rows.append(r)
    for j in range(5):
        for b in (1,3):
            r=trial(SEED+110+j,b,'IQ','bare',m=1024,steps=18,calibrated=True,
                    theta=THETA*np.sqrt(1.5),hardware_seed=SEED+211+j,stale=True)
            r['role']='final independent IQ, matrix and pump-phase holdout'
            rows.append(r)
    n,m=16,512
    w,v,x=operands(n,3,SEED,'IQ')
    waves=np.exp(2j*np.pi*np.arange(n)[:,None]*np.arange(m)/m)
    q=sort_port(waves,n,0.)
    sorted_target=np.eye(n)[:,:,None]*waves[:,None,:]
    checks = dict(sorter_all_basis_max_abs=float(abs(q-sorted_target).max()),
        sorter_recombination_max_abs=float(abs(combine(q,0.)-waves).max()),
        mesh_all_basis_max_abs=float(max(abs(mesh(a,0)[0]*mesh(a,0)[1]-a).max() for a in (w,v))))
    assert max(checks.values())<1.e-11
    SETTINGS['algebraic_unit_checks']=checks
    SETTINGS['overlap_calibration']='Calibrated variants form the complex per-connection mean product of measured-in-model unloaded reciprocal pump envelopes times matched sorter branch responses. Each supplied real weight is multiplied by sin(theta)^2 Re(H*)/|H|^2, the best REAL coefficient for that route, before the SVD. No fit to X or reference cascade outputs. Residual unintended sorter paths, depletion, finite edge and amplifier noise propagate.'
    save(rows)


if __name__=='__main__':
    main()
