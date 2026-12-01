"""Two Toeplitz conversions per Fourier projector, with native-band filtering between guides."""
import json
from pathlib import Path
import numpy as np

N, M, SEED = 64, 1024, 7021
rng = np.random.default_rng(SEED)
i = np.arange(N)
d = np.arange(1-N, N)
diff = i[:, None] - i
F = np.exp(2j*np.pi*i[:, None]*i/N)/np.sqrt(N)
A = ((i[:, None]-d >= 0) & (i[:, None]-d < N))/np.sqrt(N)
inverses = {'causal':np.vstack([np.zeros((N-1,N)),np.linalg.inv(A[:,N-1:])]),
            'two_sided':np.linalg.pinv(A)}
def field(taps):
    spec = np.zeros(M,complex)
    spec[d%M] = taps
    return np.fft.ifft(spec)*M

def mixer(wave, peak):
    scale = abs(wave).max()/peak
    p = wave/scale
    h = np.fft.fft(np.sinc(abs(p)/np.pi)*p)/M
    return h[diff%M],scale

def compile_stage(w, inv, peak, recycle=False, lap_db=0.):
    residual = np.eye(N,dtype=complex)
    actual = np.zeros_like(w,dtype=complex)
    weak = actual.copy()
    scales, energies = [], []
    for k in i:
        phase = np.exp(2j*np.pi*k*d/N)
        t1 = phase/N
        z = w@F[:,k]
        t2 = phase*(inv@(z*np.conj(F[:,k])*np.sqrt(N)))
        weak += t2[diff+N-1]@t1[diff+N-1]
        p,q = field(t1),field(t2)
        a,s = mixer(p,peak)
        b,t = mixer(q,peak)
        if recycle:
            actual += s*t*(b@a@residual)*10**(-lap_db*(N-1-k)/20)
            through = np.fft.fft(np.cos(abs(p)/s))/M
            residual = (through[diff%M]@residual)*10**(-lap_db/20)
        else:
            actual += s*t*(b@a)
        scales.append(s*t)
        energies.append([np.mean(abs(p/s)**2),np.mean(abs(q/t)**2)])
    # Source split and output combiner both use power fractions proportional to s*t.
    den = np.linalg.norm(scales) if recycle else sum(scales)
    return actual/den,den,np.linalg.norm(weak-w)/np.linalg.norm(w),np.sum(energies,axis=0)

def db(x):
    return 20*np.log10(abs(x))
def metric(y,t):
    return np.linalg.norm(y-t)/np.linalg.norm(t)

rows=[]
for B in [1,4]:
    x = rng.normal(size=(N,B))
    if B>1: x=(x+1j*rng.normal(size=x.shape))/np.sqrt(2)
    weights = rng.normal(size=(2,N,N))/np.sqrt(N)
    target = weights[1]@weights[0]@x
    for name,inv,recycle,lap_db in [(k,v,False,0.) for k,v in inverses.items()]+[('residual_two_sided',inverses['two_sided'],True,loss) for loss in (0.,.1)]:
        for peak in [.3,1.,1.55]:
            stages=[compile_stage(w,inv,peak,recycle,lap_db) for w in weights]
            raw=x
            calibrated=x
            limited=x
            proj=[]
            gain=[]
            for w,(h,den,_,_) in zip(weights,stages):
                local=w@limited
                received=h@limited
                proj.append(db(np.vdot(local,received)/np.vdot(local,local)))
                # Fixed matrix-only common complex calibration, before seeing X.
                g=np.vdot(h,w)/np.vdot(h,h)
                gain.append(db(g))
                calibrated=g*(h@calibrated)
                limited=g*min(1,10**1.5/abs(g))*received
                raw=h@raw
            rows.append(dict(layout='paired Toeplitz reader',compiler=name,return_loss_db=lap_db,B=B,peak_angle_rad=peak,
                useful_macs=N*N*B,ideal_basis_rms=max(s[2] for s in stages),
                raw_projection_db=proj,requested_gain_db=gain,
                free_gain_pair_rms=metric(calibrated,target),gain_cap_pair_rms=metric(limited,target),
                weight_angle_squared_sums_per_stage=[s[3].tolist() for s in stages],
                ideal_linear_normalizers=[s[1] for s in stages]))
Path('measurements.json').write_text(json.dumps(dict(settings=dict(N=N,fft_samples=M,seed=SEED,
    pitch_GHz=25,gain_cap_db=30,packet_ps=40,model='periodic equal-velocity undepleted two-band conversion, perfect middle-band selection and coherent temporal split/merge'), rows=rows),indent=2))

record=json.loads(Path('measurements.json').read_text())
# Two independent accumulation and replay delays. No local pump memory.
slot_ps=320.
rate=1e12/(N*slot_ps)
length=slot_ps*.299792458/2.2
site={'5mm_PPLN':[2,1.25],'MZI_routing_or_variable_tap':[6,1.],
      'native_gain_die':[1,.75],'triplexer':[4,.35],'band_filter':[3,.75],
      'carrier_trim':[3,.06],'monitor_and_dumps':[1,1.5]}
devices=sum(n*a for n,a in site.values())
def area(pitch,routing):
    return (devices+2*4*(.25**2+pitch*length/np.pi))*routing
nominal=area(.015,1.30)
scope='Prepared native and mask ports to native gain die. Two folded 320 ps loops, gate sites and filter reservations. Real filter order, guard shaping, paths and gain at load unresolved.'
record['area_ledger']=dict(area_mm2=nominal,area_kind='lower_bound',physical_scope=scope,
    device_counts_and_unit_mm2=site,device_sites_mm2=devices,
    passive_mm_each=[length,length],delay_sites_mm2=nominal/1.3-devices,
    routing_clearance_mm2=nominal*.3/1.3,track_pitch_mm=.015,bend_radius_mm=.25,
    sensitivity_track_10_25um=[area(p,1.30) for p in (.010,.025)],
    sensitivity_routing_15_45pct=[area(.015,r) for r in (1.15,1.45)])
record['parts_and_timing']=dict(policy='One input buffer and one native coherent output accumulator. Programmable output injection fractions realize the desired unit-norm temporal combiner. Input bypasses the guide between taps in the split control and recirculates its through port in residual mode. Budget six MZIs including loop load/flush, two variable couplers and routing. Two directional couplers and one phase electrode per MZI, twelve internal couplers and six drivers. No many-leaf tree, receivers or local mask storage. Three phase trims, three bias drives, one amplifier current supply. WDM and flat-top passband internal counts and monitor assemblies unverified. No specified per-tooth hardware. All named device families fixed as N doubles; a per-tooth filter implementation would fail.',
    useful_visits_per_column=2*N,useful_macs_per_guide_visit=N/2,slot_ps=slot_ps,
    vector_rate_Hz=rate,scheduled_GMAC_s_mm2_upper_bound=rate*N*N/1e9/nominal,
    bandwidth='2 packets per 320 ps across two ports, 6.25 Gpacket/s aggregate, 793.75 Gcomplex tooth settings/s including fixed projector masks. N slots per vector. Pumps have 2N-1 teeth (3.15 THz span), data and output N (1.575 THz); weak raw 3N-2 positions per guide, selected middle N. Finite-drive mixing extends beyond first order. 128, 256 and 516 caps pass per pump band; 64 fails. Width doubling to 128 takes 255 teeth spanning 6.35 THz. Two synchronized separate incident mask ports at the same nominal pump band.',
    energy='Angle squared per unit mean pump energy assumed 0.008/pJ for each conversion at 40 ps, sensitivity inversely proportional to this slope. Illustrative normalization based on models/recirculating_circular.py, unmeasured for these guides. Fresh launches even for fixed W; no on-stage reuse across columns. Native input 60000 photons per unit-amplitude tooth, illustrative, small-signal model independent of brightness. Pump depletion, ASE, gain compression, input preparation, amplifier wall power, delivery loss, pump shaping, drivers, heater bias, controls, package and cooling excluded. External sources and electronics occupy no quoted optical area.')
for row in record['rows']:
    e=np.array(row['weight_angle_squared_sums_per_stage'])/.008
    row.update(area_mm2=nominal,area_kind='lower_bound',area_ledger='area_ledger',physical_scope=scope,
        fresh_port_pJ_per_column_by_stage_and_guide=e.tolist(),
        fresh_pump_wall_fJ_MAC_by_stage=(e.sum(axis=1)*1000/.25/N**2).tolist(),
        loaded_projection_db_at_cap=[v+min(g,30) for v,g in zip(row['raw_projection_db'],row['requested_gain_db'])])
base='results/multiplier-3h/post-window-width/'
record['controls']=[]
for name,area_val,hz,file in [('8-branch resident',195.4034,1e9,'fourier64-footprint.json'),('2-branch resident',77.5,4e8,'fourier64-two-branch-footprint.json'),('2-branch direct',51.2856,4e8,'fourier64-two-branch-footprint.json')]:
    record['controls'].append(dict(layout=name,area_mm2=area_val,area_kind='assembly',area_ledger=base+file,
        physical_scope='Nominal optical assembly including bare gain dies at prepared ports; geometry unverified.',
        width=N,pitch_GHz=25,scheduled_GMAC_s_mm2=hz*N**2/area_val/1e9))
record['controls'].append(dict(layout='serial repeated Hankel, one folded FWM guide',width=64,pitch_GHz=25,
    visits=34,mask_teeth=127,guide_visits_per_second_assumed=1e12/320,area_mm2=None,area_kind='unknown',
    area_ledger='results/multiplier-area-1h/semantic/hankel-product/probe.py::floor (32-wide reference only)',physical_scope='64-wide A/B loop and stepped gain including passband internals not verified.',
    scheduled_Mvectors_s=1e6/(34*320),fresh_mask_teeth_per_vector=34*127,
    precision='No matched 64-wide loaded result. At 32-wide, depth 24, seed 117: 102.67% noiseless pair RMS after prewarp and 171.61% with ASE; 372–388 partial fJ/MAC. See semantic/hankel-product/32-prewarp.json.'))
record['limits']='One independent matrix pair per B, same W shared by the four independent complex columns and each mask freshly relaunched. Accuracy conditional on a periodic 40 ps packet, brick-wall selections, perfect timing, equal group velocities and undepleted phase-matched waves. DFG uses conjugate reversed programmer spectrum and constant phase correction. Raw projections use native complex amplitudes relative to target. No accuracy-qualified throughput for proposed stage. Fourier eight-branch has separate loaded passing panels; two-branch direct reported 20.36% RMS. No matched gain/precision density advantage established.'
Path('measurements.json').write_text(json.dumps(record,indent=2))
