"""Candidate screens for mode-selective frequency-converting dense MVMs.

E_pi2 denotes the TOTAL delivered optical energy of both FWM pumps for a
single-mode pi/2 exchange. It is a sensitivity, not a measured converter.
"""
import json
from datetime import datetime, timezone
from math import ceil, pi
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
PHOTON_FJ = 6.62607015e-34*299792458/1.54e-6*1e15
BRIGHTNESS = 60000
SEED = 26112603


def record(number, **data):
    path = ROOT / f"{number:03d}.json"
    data = dict(number=number, recorded_utc=datetime.now(timezone.utc).isoformat(), **data)
    with path.open('x') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return path


def targets(n, seed=SEED):
    rng = np.random.default_rng(np.random.SeedSequence([seed,n]))
    w = rng.normal(size=(2,n,n))
    w /= np.linalg.norm(w,axis=2,keepdims=True)
    return w


def mode(v, noise, rng):
    if not noise:
        return v
    eps = rng.normal(size=len(v))
    eps -= (eps@v)*v
    eps /= np.linalg.norm(eps)
    return np.cos(noise)*v + np.sin(noise)*eps


def program(w, groups, hop_db, gain_limit=20., order="largest_first"):
    u, s, vh = np.linalg.svd(w)
    n = len(s)
    groups = min(n,groups)
    if order == "largest_first":
        perm = np.arange(n)
    elif order == "interleave":
        perm = np.concatenate([np.arange(j,n,groups) for j in range(groups)])
    else:
        raise ValueError(order)
    chunks = np.array_split(perm,groups)
    # An internal signal is either in the input rail or the output rail in
    # each branch. Every retained path accumulates exactly L-1 loop returns.
    t = [10**(-hop_db*(len(idx)-1)/20) for idx in chunks]
    required_scale = max(groups*s[idx].max()/h for idx,h in zip(chunks,t))
    applied = min(10**(gain_limit/20),required_scale) if gain_limit is not None else required_scale
    angles = [np.arcsin(np.clip(s[idx]*groups/(required_scale*h),0,1)) for idx,h in zip(chunks,t)]
    return u, vh, chunks, angles, required_scale, applied


def evaluate(w, groups=1, hop_db=.4, mismatch=0., gain_limit=20., order="largest_first", seed=41):
    n = len(w)
    u,vh,chunks,angles,req,amp = program(w,groups,hop_db,gain_limit,order)
    k = len(chunks)
    total = np.zeros_like(w)
    rng = np.random.default_rng(seed)
    for indices, phi in zip(chunks,angles):
        x = np.eye(n)/np.sqrt(k)
        y = np.zeros_like(x)
        for step,(idx,angle) in enumerate(zip(indices,phi)):
            v = mode(vh[idx],mismatch,rng)
            out = mode(u[:,idx],mismatch,rng)
            slot = v@x
            x -= np.outer(v,slot)
            y += np.outer(out,(np.cos(angle)-1)*(out@y)+np.sin(angle)*slot)
            if step+1 != len(indices):
                x *= 10**(-hop_db/20)
                y *= 10**(-hop_db/20)
        total += y/np.sqrt(k)
    # Consumed pulses: one full retrieval rotation plus one programmed
    # insertion angle, with pair of optimally balanced FWM pumps per visit.
    equivalent_swaps = n + sum(float(np.sum(p/(pi/2))) for p in angles)
    return total*amp, dict(gain_required_db=float(20*np.log10(req)), applied_db=float(20*np.log10(amp)),
                            gain_sufficient=bool(req <= amp*(1+1e-12)), equivalent_pi2_swaps=equivalent_swaps,
                            noise_only_floor_native=float(np.sqrt(max(amp**2-1,0)/(2*BRIGHTNESS))))


def relative(a,b):
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))


def row(n,k=1,hw=.4,theta=0.,seed=SEED):
    first,second=targets(n,seed)
    a,info=evaluate(first,k,hw,theta,seed=seed)
    b,info2=evaluate(second,k,hw,theta,seed=seed+1)
    ai,_=evaluate(first,k,hw,theta,gain_limit=None,seed=seed)
    bi,_=evaluate(second,k,hw,theta,gain_limit=None,seed=seed+1)
    floor_fj=1000*info['equivalent_pi2_swaps']/(.25*n*n)
    amp_fj=(1-10**(-info['applied_db']/10))*BRIGHTNESS*PHOTON_FJ/(.121*n)
    coherence=(1+16*(1-.99*10**(-.8/10)))/17
    return dict(width=n,groups=k,visits=2*n,compute_guides_crosscoupled_core=2*k,pump_teeth=n,
                pump_span_thz=(n-1)*.025,raw_spurious_passband_unqualified=True,
                source_frequencies="N programmable pump teeth shared by extraction and insertion on homologous data rails; additional fixed reference tone and a selective ancillary idler.",
                independent_shaped_pump_slots=2*n, useful_macs_per_visit=n/2,
                worst_single_rms_at_20db=max(relative(a,first),relative(b,second)),
                pair_rms_at_20db=relative(b@a,second@first),
                pair_rms_with_unlimited_gain=relative(bi@ai,second@first),
                terminal_gain_db_values=[info['gain_required_db'],info2['gain_required_db']],
                nominal_gain_sufficient=info['gain_sufficient'] and info2['gain_sufficient'],
                terminal_amp_only_noise_rms_native=[info['noise_only_floor_native'],info2['noise_only_floor_native']],
                equivalent_pi2_by_stage=[info['equivalent_pi2_swaps'],info2['equivalent_pi2_swaps']],
                pump_fj_mac_per_pj_of_delivered_pi2=floor_fj,
                native_amp_wall_fj_mac_at_unity_assuming_sufficient_gain=(1-10**(-info['gain_required_db']/10))*BRIGHTNESS*PHOTON_FJ/(.121*n),
                partial_fresh_fj_mac_at_1pj_pi2_if_gain_sufficient=floor_fj+amp_fj if info['gain_sufficient'] else None,
                partial_17_column_fj_mac_at_1pj_pi2_if_gain_sufficient=floor_fj*coherence+amp_fj if info['gain_sufficient'] else None,
                partial_break_even_pi2_pj_if_gain_sufficient=(10-amp_fj)/floor_fj if info['gain_sufficient'] and amp_fj<10 else None)


def round_one():
    widths=(4,8,16,24,32,48,64,96,128)
    clean=[row(n) for n in widths]
    mismatch=[row(n,theta=.025) for n in (8,24,48,64)]
    record(1,parent=None,name="Sequential singular-mode extraction and deposition with Bragg-scattering FWM",
           hypothesis="The input and accumulating output can stay on their native bands while two mode-selective swaps synthesize one singular triplet; only the selected orthogonal input mode is removed on a visit.",
           construction="Compute W=U S Vᵀ electronically upstream. An asymmetric BS-FWM cell with shaped v_j pump and fixed reference couples a single accepted auxiliary idler to the selected v_j supermode of the full input. Set pi/2 to extract it. A second cell with shaped u_j pump transfers a programmed fraction into the output rail. Previously deposited orthonormal modes remain intact. Dump residual ancilla. Use N slots, then recover unity scale with output amplifier. Requires two coherent pump beams per mixer (one programmed), data and auxiliary rail; absolute pump effort for strong selective BS-FWM is unmeasured.",
           comparison="Archived serial Hankel has near N/2 dependency depth but retains N of 3N−2 idler bins. Here 2N visits exchange chosen singular modes without per-visit regenerated signal in the ideal beam-splitter model; requires intraguide mode selectivity and N programmable spectra/positions on each of two banks.",
           falsifier="Flat phase matching creates a Toeplitz coupling into many idler modes. Measure the loaded N×N mode-selective transfer at a full pi/2 internal rotation and native brightness; compare the complete two-stage fields at 20 dB maximum gain. Repeating the calculation with singular-vector misalignment and propagating the accumulated output is a first screen.",
           units="25 GHz, 40 ps; 0.4 dB per inter-slot return on data and output. Initial 25% pump efficiency, 12.1% added coherent light efficiency, 60k photons/unit. 1 pJ per pi/2 sum of both optical pumps is hypothetical. Omits mixer insertion, coefficient preparation, shape change loss, phase/noise, loaded saturation and control.",
           resident="17 independent dense X columns reuse the exact physical extraction/insertion mask and reference in its own slot on the next program frame. 99% usable pump after encounter, one .8 dB storage return, 25% refill; a bank that changes or waits 4360 turns pays fresh. Discard terminal residual.",
           source="https://doi.org/10.1103/PhysRevA.91.012323 — theoretical temporal-mode selective Bragg scattering. Demonstration of the assumed bright arbitrary 128-tooth coupling is open.",
           results=clean, sensitivity_mode_orientation_025_rad=mismatch,
           conclusion="Even with exact arithmetic, longest single nested loop exceeds the 20 dB native-restoration budget on the sample dense programs. Use group parallelization and energy/part Pareto checks next.")
if __name__=='__main__':
    round_one()
