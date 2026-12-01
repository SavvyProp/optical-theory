"""Column-striped SFG with one common pump grid and independent local homodynes.

Each guide receives a spatially distinct contiguous strip of native data teeth.
The pump has the same absolute carrier grid in every strip. Idlers therefore
have strip-specific centers. Simultaneous signed detector currents sum onto a
common row hold; the final writer regenerates the original native grid.
"""
from dataclasses import replace
from functools import lru_cache
from math import ceil, log2, sqrt

import numpy as np

from multirow_energy import Tile, budget, operands
from optimization_workload import challenge_cases, dense_case
from pump_reuse import empty_idler_mix
from search_rows import geometry, timing
from search_widerange import mapping
from sfg_system import COUPLING, Design, to_spectrum, to_time


def spectrum(c):
    n, cols, rows = c["dimension"], c["columns"], c["rows"]
    native = c["data_pitch_ghz"]
    stride, pitch, duration = geometry(c["encoding"], rows, native)
    selected = rows//2 if c.get("projection")=="single" else rows
    teeth = stride * (cols - 1) + selected
    raw = teeth + stride * (cols - 1)
    # The pump centers coincide; the fixed idler centers of two adjacent
    # strips are separated by cols native data bins on the physical grid.
    union_raw = raw + stride * (n - cols)
    return dict(local_teeth=teeth, source_teeth=teeth, pump_pitch_ghz=pitch,
                local_span_thz=(teeth-1)*pitch/1000, source_span_thz=(teeth-1)*pitch/1000,
                data_pitch_ghz=native, raw_idler_teeth=raw, raw_idler_span_thz=(raw-1)*pitch/1000,
                raw_idler_union_teeth=union_raw, raw_idler_union_span_thz=(union_raw-1)*pitch/1000,
                selected_idler_bins=selected, selected_idler_union_teeth=selected*(n//cols), packet_ps=duration)


@lru_cache(maxsize=64)
def capacity_schedules(dimension, data_pitch_ghz, pump_teeth_limit, max_pump_span_thz, rate=1.):
    """Search up to eight spatial strips and up to four packed rows per site."""
    choices = []
    for strips in (2, 4, 8):
        if dimension % strips:
            continue
        cols = dimension // strips
        for encoding, rows in (("real", 1), ("real", 2), ("iq", 2), ("iq", 4)):
            stride, pitch, duration = geometry(encoding, rows, data_pitch_ghz)
            teeth = stride * (cols - 1) + rows
            if teeth > pump_teeth_limit or (teeth - 1) * pitch > 1000 * max_pump_span_thz + 1e-9:
                continue
            for group in (dimension // 8, dimension // 4, dimension // 2, dimension):
                if group < rows:
                    continue
                visits = group // rows
                for stations in (1 << k for k in range(visits.bit_length())):
                    top = "straight" if stations == visits else "ring"
                    if timing(rows, group, stations, top, rate, duration, dimension):
                        choices.append(dict(encoding=encoding, rows=rows, columns=cols,
                                            group=group, stations=stations, topology=top,
                                            dimension=dimension, data_pitch_ghz=data_pitch_ghz, rate=rate))
    return tuple(choices)


def ledger(c):
    n, cols, rows, group = (c[k] for k in ("dimension", "columns", "rows", "group"))
    stride, pitch, duration = geometry(c["encoding"], rows, c["data_pitch_ghz"])
    t = Tile(rows, cols, group, pitch, n)
    strips = t.strips
    sc = timing(rows, group, c["stations"], c["topology"], c["rate"], duration, n)
    if sc is None:
        raise ValueError("Packet collision in the row schedule")
    v = np.arange(t.visits)
    lap = v // c["stations"] if c["topology"] == "ring" else 0
    tr = 10**(-(c.get("hop_db", .2)*v + c.get("return_db", .2)*lap)/10)
    data_excess_db = .2 * max(1, ceil(log2(n//group))) + .15*log2(strips)
    d = replace(Design(), slope_ratio=c["slope"], read_rms=c["read_rms"],
                clip=c.get("clip", 3.), gvectors_per_second=c["rate"],
                input_transmission=.85*10**(-data_excess_db/10),
                weight_efficiency=.25*10**(-.2/10), lo_efficiency=.25/strips,
                collection=.4 if c.get("projection")=="single" else .8)
    # With strip-specific reference L and renormalized signal m, variance
    # is [B(L+v_e)+m*q]/(4Lm), q=1 or 2 for real or I/Q. Hence m=B*m0
    # for the m0 found by the single receiver formula. Tile.strips already
    # contributes exactly B to the source brightness and the B LOs are above.
    b = budget(t, d, isolated=True, quadrature_load=2. if c["encoding"]=="iq" else 1.,
               visit_transmission=tr, input_headroom=c.get("input_headroom", d.clip))
    balance = c["power_scale"]
    b = replace(b, transfer=b.transfer*balance, signal=b.signal*strips, pump=b.pump*balance,
                regen=b.regen/balance, initial=d.driver_fj_per_row/n +
                (b.initial-d.driver_fj_per_row/n)/balance, port_photons=b.port_photons/balance)
    teeth = spectrum(c)["local_teeth"]
    return t, d, b, np.sqrt(tr), sc, teeth, duration


def propagate(c, t, d, b, amplitudes, w, x, sx, sy, refine=False):
    n, strips, cols, rows = t.dimension, t.strips, t.cols, t.rows
    copies = n//t.group
    inputs, outputs, addr, _, samples = mapping(c["encoding"], rows, cols)
    if c.get("projection")=="single":
        if c["encoding"]!="iq":
            raise ValueError("Split I/Q readout needs complex pump coefficients")
        outputs = np.tile(outputs[:rows//2], 2)
        addr = outputs[:,None]-inputs
    samples *= 2 if refine else 1
    scale = sqrt(b.signal/(d.collection*b.transfer))
    native = np.zeros((strips, len(x), samples), complex)
    native[..., inputs] = scale*(x*sx).reshape(len(x),strips,cols).transpose(1,0,2)
    data = np.broadcast_to(to_time(native, samples), (copies,*native.shape))
    weights = (w*sy[:,None]*sx).reshape(copies,t.visits,rows,strips,cols).transpose(0,1,3,2,4)
    z = np.zeros((strips,len(x),copies,t.visits,rows),complex)
    coupling = COUPLING*sqrt(d.slope_ratio)
    for v in range(t.visits):
        pump = np.zeros((copies,strips,samples),complex)
        if c["encoding"]=="iq":
            half = rows//2
            pump.real[...,addr[:half]] = weights[:,v,:,:half,:]
            pump.imag[...,addr[half:]] = weights[:,v,:,half:,:]
        else:
            pump[...,addr] = weights[:,v]
        field = to_time(pump,samples)[:,:,None,:] * (sqrt(b.transfer)/(coupling*amplitudes[v]))
        data, _, idler = empty_idler_mix(data,field,coupling)
        part = to_spectrum(idler)[...,outputs]
        if c["encoding"]=="iq":
            part[...,half:] *= -1j
        z[:,:,:,v,:] = part.transpose(1,2,0,3)
        if v+1<t.visits:
            data *= amplitudes[v+1]/amplitudes[v]
    return z.reshape(strips,len(x),n)*sy/(scale*sqrt(b.transfer))


def observe_strips(z, d, b, rng):
    ref = sqrt(b.reference)
    light = sqrt(b.signal)*z
    mean = (len(z)*b.reference+np.sum(abs(light)**2,axis=0))/2
    difference = ref*light.sum(axis=0).real
    samples = (48, *mean.shape)
    charge = rng.poisson(np.maximum(mean+difference,0),samples)-rng.poisson(np.maximum(mean-difference,0),samples)
    variance = 2*1.380649e-23*300*d.reset_cap_ff*1e-15/(1.602176634e-19)**2+d.receiver_electrons_rms**2
    charge = charge+rng.normal(0,sqrt(len(z)*variance),samples)
    return charge/(2*ref*sqrt(b.signal))


def score(c, seed, tests, vectors, validation, stress_only=False):
    t,d,b,a,sc,teeth,duration = ledger(c)
    n, strips, rows, group = t.dimension,t.strips,t.rows,t.group
    prng = np.random.default_rng(2596)
    sx,sy = prng.choice([-1.,1.],(2,n))
    rng = np.random.default_rng(seed)
    noise = np.random.default_rng(seed+43301)
    def light(w,x,fine=False):
        return propagate(c,t,d,b,a,w,x,sx,sy,fine)
    w,x = operands(rng,2*vectors,n)
    truth = x@w.T
    uncalibrated = light(w,x).sum(axis=0).real
    shape = (len(x),n//group,t.visits,rows)
    gain = ((truth*uncalibrated).reshape(shape).sum(axis=(0,1,3))/
            (uncalibrated**2).reshape(shape).sum(axis=(0,1,3)))
    gain = np.tile(np.repeat(gain,rows),n//group)
    def read(z):
        sampled = observe_strips(z,d,b,noise)
        return np.clip(gain*sampled+noise.normal(0,d.output_field_error,sampled.shape),-d.clip,d.clip)
    per = []
    total_error=total_target=0.
    refinement = 0.
    for i in range(0 if stress_only else tests):
        w,x = dense_case(seed,i,vectors,n)
        z = light(w,x)
        y = x@w.T
        error = np.square(read(z)-y).sum()/48
        target = np.square(y).sum()
        total_error+=error
        total_target+=target
        per.append(sqrt(error/target))
        if validation and i==0:
            refinement = float(np.linalg.norm(z[:,:1].sum(axis=0)-light(w,x[:1],True).sum(axis=0))/np.linalg.norm(y[:1]))
    rr = sc["guides"]
    copies=n//group
    parts=dict(guides=rr*strips, return_loops=sc["rings"]*strips,
               balanced_receivers=rr*strips*rows, hold_cells=sc["holds"],
               signed_current_routers=rr*strips*rows, analog_partial_summers=rr*rows,
               local_reference_banks=rr*strips, pump_injection_ports=rr*strips,
               pump_rejection_filters=rr*strips, idler_selectors=rr*strips,
               data_splitters=(copies-1)*strips, input_delay_paths=(copies-1)*strips if c["topology"]=="straight" else 0,
               routing_switches=strips*(sc["rings"] if c["topology"]=="ring" else copies-1),
               column_wavelength_routers=1,input_encoders=n, output_encoders=n,
               comb_multiplexers=2,comb_demultiplexers=2)
    if c.get("projection")=="single":
        parts["quadrature_signal_splitters"] = rr*strips*(rows//2)
    rails=dict(pump=b.pump,output=b.regen,lo=b.lo,initial_input_and_driver=b.initial,
               receiver_driver_controls=b.electronic+(strips-1)*d.receiver_fj_per_row/n,
               partial_sum_routing=(strips-1)*60./n,extra_routing_and_hold=strips*2000./n**2)
    result=dict(architecture=f"{rows}x{t.cols} row SFG, same-pump-grid signed strip sum", feasible=True,
                universal=True,boundary="isolated",precision_basis="propagation",dimension=n,
                rate_gvec_s=c["rate"],slope=c["slope"],weight_reuse_vectors=1,parts=parts,
                guides=parts["guides"],rails_fj_mac=rails,energy_fj_mac=sum(rails.values()),
                rms=sqrt(total_error/total_target) if total_target else None,rms_worst=max(per,default=None),
                matrix_count=tests,vectors_per_matrix=vectors,
                visits=(n//rows)*strips,macs_per_visit=rows*t.cols,pump_teeth=teeth,
                data_pitch_ghz=c["data_pitch_ghz"],pump_pitch_ghz=t.spacing_ghz,
                packet_ps=duration,timing=sc,minimum_passive_data_transmission=float(a[-1]**2),
                input_headroom=c.get("input_headroom",d.clip),signed_headroom=d.clip,
                pump_frequency_centers=1,idler_frequency_centers=strips,regime="fresh-independent-spatial-strip-pumps")
    if validation:
        pattern=np.ones(n); pattern[:n//2-5]=-1
        near=sy[:,None]*(sx*pattern/sqrt(n))[None,:]
        target=sx[None,:]@near.T
        result["inrange_crest_deterministic_rms"]=float(np.linalg.norm(np.clip(gain*light(near,sx[None,:]).sum(axis=0).real,-d.clip,d.clip)-target)/np.linalg.norm(target))
        result["inrange_crest_target"]=float(np.max(abs(target)))
        result["refinement"]=refinement
        cases={}
        targets = challenge_cases(seed,n)
        targets["in_range_code_2596"] = near,sx[None,:]
        for key,(w,x) in targets.items():
            y=x@w.T; observed=read(light(w,x))
            e=observed-y
            cases[key]=dict(relative_rms=float(np.sqrt(np.mean(e**2)/np.mean(y**2))),
                            absolute_rms=float(np.sqrt(np.mean(e**2))),target_max=float(np.max(abs(y))))
            if key=="aligned_and_cancelling":
                cases[key]["null_absolute_rms"]=float(np.sqrt(np.mean(e[:,1]**2)))
        result["structured"]=cases
    if c.get("projection")=="single":
        result["architecture"] += " with split I/Q idler"
    result.update(spectrum(c))
    return result


def evaluate(c,seed):
    return score(c,seed,2,4,False)


def validate(c,seed):
    return score(c,seed,8,12,True)


def challenge(c,seed):
    return score(c,seed,0,12,True,stress_only=True)["structured"]
