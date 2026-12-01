"""Undepleted two-band frequency conversion on a periodic flat-top packet."""
import json
from pathlib import Path
import numpy as np

N, Q, M, seed = 64, 4, 2048, 271103
G, slot = N//Q, 400
rng = np.random.default_rng(seed)
W = rng.normal(size=(2,N,N))/np.sqrt(N)
X = (rng.normal(size=(N,8))+1j*rng.normal(size=(N,8)))/np.sqrt(2)
k = np.arange(N)
freq = np.fft.fftfreq(M)*M
rows = []
def temporal(h):
    return np.fft.ifft(h)*M

def convert(h):
    # Solution of lossless undepleted frequency conversion at each time sample.
    p = temporal(h)
    return p*np.sinc(abs(p)/np.pi)

def rms(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))

def transfer(w, spacing, strength, read_strength):
    sel = N-1+spacing*np.arange(Q)
    period = 2**int(np.log2(spacing))
    selector = np.ones(M,dtype=complex)
    for j in range(int(np.log2(period))):
        selector *= (1+np.exp(-2j*np.pi*(freq-sel[0])*2**j/period))/2
    out = np.zeros_like(w,dtype=complex)
    pump = 0.
    for g in range(G):
        h = np.zeros(M,complex)
        r = np.zeros(M,complex)
        for j,s in enumerate(sel):
            h[s-k] += w[Q*g+j]*strength
            r[(s-Q*g-j)%M] = read_strength
        pump += np.sum(abs(h)**2)
        first = np.fft.fft(convert(h))/M
        second = np.fft.fft(convert(r).conj())/M
        # Circular index implements the periodic temporal model, not wrap at native N.
        idlers = first[(np.arange(M)[:,None]-k)%M]*selector[:,None]
        out += second[(k[:,None]-np.arange(M))%M]@idlers
    # Passive equal fanout then equal combiner. 3 dB more for 2-window guard.
    return out/(G*np.sqrt(2)), pump

def delay_area(length):
    return 1.28*length*.015+np.pi*.25**2
tree_depth = int(np.log2(G))
def ledger(slot_ps):
    mmps = .299792458/2.2
    # Two binary time trees, each level a 3dB coupler plus timed 2x2 MZI.
    d = {'nonlinear_guides':2*1.25,'gain_die':.75,'triplexers':4*.35,
         'binary_tree_switches_and_guard_switch':2*tree_depth+1.,
         'binary_tree_and_guard_splitters':(2*tree_depth+1)*.035,
         'interleaver_couplers_and_trims':6*(2*.035+.06),
         'native_band_filter':.75,'monitor_dump_and_access_taps':1.5,
         'tree_delays':2*sum(delay_area(mmps*slot_ps*2**j) for j in range(tree_depth)),
         'interleaver_delays':sum(delay_area(mmps*40*2**j/N) for j in range(6)),
         'guard_delay':delay_area(mmps*40)}
    return dict(d,routing_clearance=.30*sum(d.values()))
area = ledger(slot)
for spacing,s,t in [(32,.015,.015),(64,.015,.015),(64,.16,.3),(64,.32,.45)]:
    (a,p),(b,q)=[transfer(w,spacing,s,t) for w in W]
    gain=s*t/(G*np.sqrt(2))
    for B in [1,8]:
        x=X[:,:B]
        y=W[0]@x
        z=W[1]@y
        # Diagnostic gain fit over all basis inputs independently in each stage.
        fits=[float(np.vdot(w,m).real/np.vdot(w,w).real) for w,m in zip(W,[a,b])]
        v=b@a@x
        wall=[1000*(2*e+G*Q*t*t)/10/.25/N**2 for e in (p,q)]
        rows.append(dict(spacing=spacing,s=s,t=t,B=B,macs=N*N*B,
            visits_each_guide=G*B,selected_rows_per_visit=Q,
            area_mm2=sum(area.values()) if spacing==64 else None,
            area_kind='lower_bound' if spacing==64 else 'unknown',
            area_ledger='settings.area_ledger_400ps; spacing 32 changes to five interferometers' ,
            physical_scope='prepared ports through bare native gain die; native filter and monitor internals unspecified',
            pair_rms_nominal=rms(v/gain**2,z),
            pair_rms_after_30db_each=rms(1000*v,z),
            pair_rms_after_scalar_fit=rms(v/np.prod(fits),z),
            signed_real_pair_rms=rms(b@a@x.real/np.prod(fits),z.real),
            raw_gain_db=[20*np.log10(f) for f in fits],
            min_projected_gain_db_after_30db=min(30+20*np.log10(np.min(
                (np.sum(u.conj()*pred,axis=0)/np.sum(abs(u)**2,axis=0)).real))
                for u,pred in [(y,a@x),(W[1]@(a@x),v)]),
            pump_only_wall_fj_mac=wall,incoming_optical_pj_per_vector=[v*4096*.25/1000 for v in wall]))
# Independently replace both matrices for each column as well as refreshing photons.
fresh_z, fresh_est, fresh_loaded, gains, energies = [], [], [], [], []
for x in X.T:
    pair = rng.normal(size=(2,N,N))/np.sqrt(N)
    u, v = x.copy(), x.copy()
    overall_fit = 1.
    for w in pair:
        a, p = transfer(w,N,.16,.30)
        target = w@v
        overall_fit *= np.vdot(w,a).real/np.vdot(w,w).real
        u, v = w@u, a@v
        gains.append(30+20*np.log10((np.vdot(target,v)/np.vdot(target,target)).real))
        energies.append((2*p+G*Q*.30**2)/10)
    fresh_z.append(u)
    fresh_est.append(v/overall_fit)
    fresh_loaded.append(v*1000)
rows.append(dict(layout='four-row periodic selector',program='independent new W pair for every column',
    B=8,macs=N*N*8,visits_each_guide=G*8,area_mm2=sum(area.values()),area_kind='lower_bound',
    area_ledger='settings.area_ledger_400ps',physical_scope='prepared ports through bare native gain die',
    pair_rms_after_scalar_fit=rms(np.array(fresh_est),np.array(fresh_z)),
    pair_rms_after_30db_each=rms(np.array(fresh_loaded),np.array(fresh_z)),
    min_projected_gain_db_after_30db=min(gains),optical_pj_range_per_stage_vector=[min(energies),max(energies)]))
bounds = []
for w in W:
    nuclear = np.linalg.svd(w,compute_uv=False).sum()
    cap = 10**1.5/np.sqrt(2)
    bounds.append(dict(target_nuclear_norm=nuclear,
        exact_target_max_loaded_gain_db=20*np.log10(cap/nuclear),
        min_unit_scale_relative_basis_rms=(nuclear-cap)/(np.sqrt(N)*np.linalg.norm(w))))
# Direct check of the sampled coefficient-address rank before nonlinear conversion.
address_tests = []
for d in [32,64]:
    address = (N-1+d*np.arange(Q)[:,None]-k).ravel()
    rank = len(np.unique(address))
    address_tests.append(dict(spacing=d,requested_weights=Q*N,distinct_addresses=rank,
        raw_first_order_SFG_teeth=int(address.max()+N),first_order_wanted_idlers=Q))
Path('measurements.json').write_text(json.dumps(dict(settings=dict(seed=seed,N=N,Q=Q,M=M,
    nuclear_bound=bounds,address_tests=address_tests,weight='iid normal variance 1/N, two independent stages',input='independent complex Gaussian; real projection also tested',
    pitch_GHz=25,packet_ps=40,slot_ps=slot,area_ledger_400ps=area,
    area_200ps_mm2=sum(ledger(200).values()),pump_slope_angle_squared_per_pj=10,
    source_efficiency=.25,energy='double-duration SFG masks, single-window DFG reads; optical joules derived from assumed slope',
    idealizations='periodic interior, no walkoff, ideal 40 ps DFG read gate, ideal native passband, noiseless amplifier'),rows=rows),indent=2)+'\n')
