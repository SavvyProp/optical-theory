"""Additional optically programmed architectures in the archive-derived search grammar."""
from contextlib import redirect_stdout
from functools import lru_cache
from io import StringIO
from math import sqrt

import numpy as np

from coded_multirow import Layout
from pump_reuse import Return, ensemble, point, propagate
from optimization_workload import challenge_cases, dense_case
import search_pair_bounds
import search_reference_codes
import search_native_dfg
import search_circulant
import search_rows
import search_charge
import search_selective
import search_widerange
from sfg_system import N  # Also configures the archived module search path.
from hankel_displacement_memory import encode, read
from hankel_displacement_energy import DC, LASER, MEMORY_COST, MIN_VISIT_NS, SLOT_PS, REFERENCE_PS


FAMILIES = ("wide", "wide robust", "pair", "stored pump", "frequency shift", "reference code",
            "native DFG", "circular SFG", "charge SFG", "bounded launch", "selective SFG")


def propose(rng, parent=None, options=FAMILIES):
    design = parent["design"] if parent and rng.random() < .85 else str(rng.choice(options))
    config = parent["settings"] if parent and parent["design"] == design else None
    if design == "wide":
        settings = search_widerange.propose(rng, config)
    elif design == "wide robust":
        settings = search_widerange.propose_robust(rng,config)
    elif design == "selective SFG":
        settings = search_selective.propose(rng,config,single=bool(rng.integers(2)))
    elif design == "charge SFG":
        settings = search_charge.propose(rng,config)
    elif design == "pair":
        settings = search_pair_bounds.propose(rng, config)
    elif design == "reference code":
        settings = search_reference_codes.propose(rng, config)
    elif design == "native DFG":
        settings = search_native_dfg.propose(rng, config)
    elif design == "circular SFG":
        settings = search_circulant.propose(rng, config)
    elif design == "bounded launch":
        settings = search_rows.propose(rng,config)
        settings["input_headroom"] = sqrt(3)
        settings["clip"] = float(rng.choice([2.75,3.,3.25,4.])) if not config or rng.random()<.2 else config["clip"]
    else:
        if design == "stored pump":
            axes = dict(batch=[1, 2, 3, 4, 6], slope=[1., 4.], fraction=[.65,.75,.85,.95,1.],
                        delay_fs=[0., 2., 5.], loop_db=[.8, 1.5])
        else:
            axes = dict(width=[32,64], reference_mw=[20.,35.,50.,75.], pilot_mw=[3.,6.,10.,15.],
                        rf_mw=[0.,5.,10.], loss_db=[1.,4.7], shifter_spur_db=[-25.,-35.,-45.])
        settings = {} if config is None else dict(config)
        for key in (axes if not settings else [str(rng.choice(list(axes)))]):
            settings[key] = rng.choice(axes[key]).item()
    return {"design":design, "settings":settings}


def stored_pump(c, seed, validate=False):
    l = Layout(columns=N, stride=1, group=64)
    route = Return(c["batch"], loop_db=c["loop_db"], delay_fs=c["delay_fs"], launch_fraction=c["fraction"])
    _, budget = point(l, route, c["slope"])
    matrices, probes = (8, 12) if validate else (1, 1)
    with redirect_stdout(StringIO()):
        stats = ensemble(l, route, c["slope"], matrices, probes, seed, shared_panel=validate)
    return dict(architecture="SFG paired rows with timed weight injection and return",
                regime=f"{c['batch']} vectors per matrix, separate real pumps, {c['slope']:g}x at 20 ps",
                universal=True, boundary="isolated", rate_gvec_s=1., energy_fj_mac=budget.total,
                guides=32, parts={"nonlinear_guides":32,"pump_ports":32,"idler_sorters":32,
                                  "pump_idler_separators":32,"balanced_receivers":64,"data_splitters":1,
                                  "routing_switches":1,"feedback_switches":32,"return_delays":32,
                                  "external_iq_hybrids":32,"hold_cells":488,"input_modulators":128,
                                  "output_modulators":128,"input_output_demux_mux":4,
                                  "simultaneously_addressed_pump_tones":32*129},
                feasible=True, precision_basis="propagation", matrix_count=matrices, vectors_per_matrix=probes*c["batch"], **stats,
                visits=64, teeth=129, pump_pitch_ghz=50., pump_span_thz=6.4, packet_ps=20.,
                aligned_error_floor=1-3/sqrt(N), weight_reuse_vectors=c["batch"],
                input_pitch_ghz=50., output_pitch_ghz=50., loop_db=c["loop_db"],
                notes="Shared matrix across batch only, 1 ns pump return. "
                      "Complete input and regenerated output, pre-encoded optical weights. "
                      "500 ps local slots; dedicated 32 local broadband pump-return paths.")


@lru_cache(maxsize=32)
def displacement_program(width, seed, spur_db):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(N, N))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    x = rng.uniform(-sqrt(3), sqrt(3), (N, 8))
    total_side, worst_weight = 0., 0.
    ideal, with_spur = np.zeros_like(x), np.zeros_like(x)
    for i in range(0, N, width):
        rr = slice(i, i+width)
        for j in range(0, N, width):
            cc = slice(j, j+width)
            taps = encode(w[rr, cc])
            square = np.sum(abs(taps)**2, axis=1)
            total_side += float(sum(square))
            worst_weight = max(float(max(square)), worst_weight)
            ideal[rr] += read(taps, x[cc]).real
            with_spur[rr] += read(taps, x[cc], carrier_ratio=10**(spur_db/20)).real
    np.testing.assert_allclose(ideal, w @ x, atol=1e-12)
    return total_side, worst_weight, float(np.linalg.norm(with_spur-ideal)/np.linalg.norm(ideal))


def displacement(c, seed):
    width = c["width"]
    total_side, worst_weight, spur_error = displacement_program(width, seed, c["shifter_spur_db"])
    blocks = (N//width)**2
    visits = blocks*width
    ref = visits*c["reference_mw"]*REFERENCE_PS / (1000*LASER)
    pilot = visits*c["pilot_mw"]*REFERENCE_PS / (1000*LASER)
    weights = total_side*c["pilot_mw"]*SLOT_PS / 1000 * MEMORY_COST
    rf = visits*c["rf_mw"]*MIN_VISIT_NS/.30
    fj_floor = (ref+pilot+weights+rf)*1000/(DC*N*N)
    gain = 1 / (.468*c["reference_mw"]*c["pilot_mw"]/50**2 * 10**(-c["loss_db"]/10))
    peak = (1+worst_weight)*c["pilot_mw"]
    return dict(architecture="FWM displacement memory, shifted query and circulating answer",
                regime=f"{width}-coordinate tiles, tapped-memory archive power floor",
                universal=True, boundary="reference, pilot, weight and RF lower bound",
                feasible=bool(peak <= 100 and gain >= 1), precision_basis="shifter_only",
                energy_fj_mac=fj_floor, rms=spur_error, guides=blocks, rate_gvec_s=1/(width*MIN_VISIT_NS),
                parts={"nonlinear_guides":blocks, "frequency_shifters":blocks, "four_wave_reference_ports":blocks,
                       "data_return_loops":blocks,"signal_amplifiers":blocks,"pump_memory_loops":blocks,
                       "output_partial_combiners":N//width,"input_spectral_demux":1,"output_spectral_mux":1},
                matrix_count=1, visits=visits, teeth=width+1, pump_pitch_ghz=50., packet_ps=20.,
                pump_span_thz=(2*width-1)*.05, pump_peak_mw=peak, requested_amp_db=10*np.log10(gain),
                notes="Delay at least 0.286 ns/visit; vector rate shown is an upper bound for one context. "
                      "DFT-free exact read checked on one supplied signed W. RMS is shifter-only spur error. "
                      "No allowance for signal gain restoration, noise, row/column fan-in or port generation. "
                      "Zero RF is an ideal screening limit, not a free frequency shifter.")


def evaluate(config, seed):
    design, c = config["design"], config["settings"]
    if design in ("wide","wide robust"):
        return search_widerange.evaluate(c, seed)
    if design == "selective SFG":
        return search_selective.evaluate(c,seed)
    if design == "charge SFG":
        from search_hankel import masked_evaluate
        return masked_evaluate(c,seed,False)
    if design == "pair":
        return search_pair_bounds.evaluate(c, seed)
    if design == "reference code":
        return search_reference_codes.evaluate(c, seed)
    if design == "native DFG":
        return search_native_dfg.evaluate(c, seed)
    if design == "circular SFG":
        return search_circulant.evaluate(c,seed)
    if design == "bounded launch":
        return search_rows.evaluate(c,seed)
    if design == "stored pump":
        return stored_pump(c, seed)
    if design == "frequency shift":
        return displacement(c, seed)
    raise ValueError(f"Unknown archive design: {design}")


def validate(config, seed):
    if config["design"] == "charge SFG":
        from search_hankel import masked_evaluate
        return masked_evaluate(config["settings"],seed,True)
    if config["design"] == "selective SFG":
        return search_selective.validate(config["settings"],seed)
    if config["design"] == "bounded launch":
        return search_rows.validate(config["settings"],seed)
    if config["design"] == "circular SFG":
        return search_circulant.validate(config["settings"],seed)
    if config["design"] in ("wide","wide robust"):
        return search_widerange.validate(config["settings"], seed)
    if config["design"] == "stored pump":
        return stored_pump(config["settings"], seed, validate=True)
    return evaluate(config, seed)


def challenge(config, seed):
    if config["design"] == "bounded launch":
        return search_rows.challenge(config["settings"],seed)
    if config["design"] in ("wide","wide robust"):
        return search_widerange.challenge(config["settings"],seed)
    if config["design"] != "stored pump":
        return {}
    c = config["settings"]
    batch = c["batch"]
    layout = Layout(columns=N, stride=1, group=64)
    route = Return(batch, loop_db=c["loop_db"], delay_fs=c["delay_fs"], launch_fraction=c["fraction"])
    signals = np.random.default_rng(1901).choice([-1.,1.],size=N)
    w,x = dense_case(14028,0,batch*12)
    x = x.reshape(batch,12,N)
    z = propagate(layout,route,c["slope"],w,x,signals)[0].real
    gains = np.sum((x@w.T)*z,axis=(1,2))/np.sum(z*z,axis=(1,2))
    cases = challenge_cases(seed)
    pattern = np.ones(N)
    pattern[:N//2-5] = -1
    cases["inrange_crest"] = (np.tile(signals*pattern/sqrt(N),(N,1)), signals[None,:])
    cases["full_range"] = (np.ones((N,N))/sqrt(N),np.full((1,N),sqrt(3)))
    result = {}
    for name,(w,x) in cases.items():
        inputs = np.tile(x,(batch,1,1))
        z = propagate(layout,route,c["slope"],w,inputs,signals)[0].real
        truth = inputs@w.T
        emitted = np.clip(gains[:,None,None]*z,-3,3)
        result[name] = dict(deterministic_rms=float(np.linalg.norm(emitted-truth)/np.linalg.norm(truth)),
                            target_peak=float(np.max(abs(truth))),emitted_peak=float(np.max(abs(emitted))))
    return result
