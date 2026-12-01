"""Fold direct coherent DFG rows into time slots using archived single-step frequency shifts.

This conditional screen assumes a single accepted idler mode *inside* each
DFG guide. It checks the native comb, depletion and amplifier load including
aligned outputs. The selective 128-mode transfer has not been established.
"""
from functools import lru_cache
from math import asinh, ceil, sqrt

import numpy as np

from coherent_system import N, PUMP_PHOTON_PJ, SIGNAL_PHOTON_PJ
from optimization_workload import dense_case


def propose(rng,parent=None):
    axes = dict(rows_per_guide=[2,4,8], rate=[.25,.5,1.], gain=[32.,100.,250.],
                slope_per_pj=[.0025,.1,1.,5.,10.], shifter_db=[1.,4.7],
                shifter_mw=[5.,10.], read_rms=[.055,.07,.085], amp_bias_mw=[30.,50.])
    c = {} if parent is None else dict(parent)
    for k in (axes if not c else [str(rng.choice(list(axes)))]):
        c[k] = rng.choice(axes[k]).item()
    return c


def matched(r,load,overlap,steps=48):
    # Vectorized version of coherent_system.propagate. Every real row lives
    # in one selected idler mode coupled to its full programmed pump vector.
    u = np.zeros_like(overlap)
    v = np.sqrt(load)*overlap
    step = r/steps
    def acc(u):
        return (1-load-2*u*u)*u
    for _ in range(steps):
        k1,k2 = v,acc(u)
        k3,k4 = v+step*k2/2,acc(u+step*k1/2)
        k5,k6 = v+step*k4/2,acc(u+step*k3/2)
        k7,k8 = v+step*k6,acc(u+step*k5)
        u += step*(k1+2*k3+2*k5+k7)/6
        v += step*(k2+2*k4+2*k6+k8)/6
    return u


@lru_cache(maxsize=16)
def probes(seed):
    w,x = dense_case(seed,0,12)
    return x,x@w.T


def evaluate(c,seed):
    rows,rate,G = c["rows_per_guide"],c["rate"],c["gain"]
    banks = N//rows
    spacing = 1000/(rate*rows)
    # Each bank works at one fixed idler wavelength, time-demultiplexes the
    # rows, and shifts row r through r separate 50 GHz single-sideband cells.
    # Every branch receives a physical delay to release all rows together.
    shift = np.arange(N)%rows
    num_shifters = banks*rows*(rows-1)//2
    data_t = .8*10**(-.2*np.log2(rows)/10)
    out_t = .8*10**(-(.2*np.log2(rows)+c["shifter_db"]*shift+.10*(rows-1-shift)*spacing/1000)/10)
    conversion = N/(data_t*out_t*G)
    r = np.arcsinh(np.sqrt(conversion))
    pump_pj = r*r/c["slope_per_pj"]
    photons = pump_pj/PUMP_PHOTON_PJ
    added_noise = N/data_t+1.58*(G-1)
    m = (1+2*added_noise)/(4*c["read_rms"]**2)
    scale = np.sqrt(G*out_t*photons/m)
    def emit(x,truth,fine=False):
        norms = np.linalg.norm(x,axis=1,keepdims=True)
        load = data_t*m*norms**2/(N*photons)
        overlap = np.divide(truth,norms,out=np.zeros_like(truth),where=norms>0)
        return scale*matched(r,load,overlap,96 if fine else 48)
    x,truth = probes(seed)
    y = emit(x,truth)
    pump_var = (N-1+(r/np.tanh(r))**2)/(4*photons)
    propagation = np.mean((y-truth)**2)
    rms = sqrt((propagation+c["read_rms"]**2+np.mean(pump_var))/np.mean(truth**2))
    signed = np.full((1,N),sqrt(3))
    truth_worst = np.full((1,N),sqrt(3*N))
    aligned = emit(signed,truth_worst,True)
    def power(output):
        coherent_pj = m*SIGNAL_PHOTON_PJ*np.mean(np.sum(output**2,axis=1))
        # At least the larger of standing bias and wall work needed to produce
        # the coherent output increment and stimulated/amplifier noise.
        amp_light = (1-1/G)*coherent_pj+1.58*(G-1)*N*SIGNAL_PHOTON_PJ
        return max(c["amp_bias_mw"]/rate,amp_light/.121)
    shifter_rf = num_shifters*c["shifter_mw"]/rate
    ledger = dict(weight_light=float(sum(pump_pj))/.25,input_light=m*SIGNAL_PHOTON_PJ*N/.4,
                  data_drives=60.*N/1000,selector_and_phase_bias=10/rate,
                  switch_events=.020*N,shifter_rf=shifter_rf,amp=power(y))
    total_pj = sum(ledger.values())
    full_saturation = total_pj-ledger["amp"]+power(truth_worst)
    valid_timing = spacing>=180
    return dict(architecture="Time-folded row-selective DFG with native coherent output",
                regime=f"{c['slope_per_pj']:g} per pJ selective DFG, {rows} rows per guide",
                universal=True, feasible=bool(valid_timing and max(pump_pj)<=2),
                boundary="conditional rank-one DFG and ideal single-sideband shift",
                precision_basis="selective-mode propagation",energy_fj_mac=1000*total_pj/N**2,
                rms=rms, guides=banks,visits=N,matrix_count=1,rate_gvec_s=rate,
                rails_pj=ledger,teeth=N+1,pump_pitch_ghz=50.,pump_span_thz=6.4,
                packet_ps=20., macs_per_visit=N, slot_spacing_ps=spacing,
                pump_peak_mw=float(1000*max(pump_pj)/20), archive_100mw_cap=bool(max(pump_pj)<=2),
                aligned_deterministic_rms=float(np.linalg.norm(aligned-truth_worst)/np.linalg.norm(truth_worst)),
                full_range_amplifier_energy_fj_mac=1000*full_saturation/N**2,
                grid_refinement=float(np.linalg.norm(emit(x[:1],truth[:1],True)-y[:1])/np.linalg.norm(truth[:1])),
                parts=dict(nonlinear_guides=banks,data_temporal_splitters=banks,
                           idler_mode_selectors=banks,output_temporal_demux=banks,frequency_shifters=num_shifters,
                           retiming_paths=N-banks,output_wdm_mux=1,output_comb_amplifiers=1,
                           balanced_receivers=0,hold_cells=0,input_modulators=N,pump_ports=banks),
                notes="Both operand generation and pump delivery priced, transparent native optical output. "
                      "Common 20 ps matched mode and sufficient gain bandwidth assumed. Single selected idler "
                      "inside each guide, spur-free shifts and linear shared amplifier are unverified. "
                      "RF allocation is continuous wall power per 50 GHz shifter. Aligned energy specifies "
                      "minimum work to restore ideal field, in addition to explicit depletion error.")
