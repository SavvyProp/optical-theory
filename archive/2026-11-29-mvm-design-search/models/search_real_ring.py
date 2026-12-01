"""Design search adapter for the full-width real interleaved SFG data ring."""
from dataclasses import replace
from math import sqrt

import numpy as np

from interleaved_ring import BASE, STATIONS, TILE, electrical, powers
from multirow_energy import observe, operands, project
from optimization_workload import challenge_cases, dense_case
from sfg_system import N


def propose(rng, parent=None):
    ranges = {"read_rms": (.055, .105), "clip": (2.5, 4.5)}
    config = {"slope": int(rng.choice([1, 3]))} if parent is None else dict(parent)
    for key, (lo, hi) in ranges.items():
        value = rng.uniform(lo, hi) if parent is None else parent[key] + rng.normal(0, (hi-lo)*.13)
        config[key] = round(float(np.clip(value, lo, hi)), 4)
    return config


def calibrated(config):
    d = replace(BASE, slope_ratio=config["slope"], read_rms=config["read_rms"], clip=config["clip"])
    b, energy = electrical(d, .2)
    transmission = powers(d, .2)
    # Share the same offline calibration examples among design alternatives.
    # Four fixed gains model the progressive data depletion in each lap.
    cal_w, cal_x = operands(np.random.default_rng(14028), 3)
    def propagate(w, x, refine=False):
        return project(TILE, d, b, w, x, 4096 if refine else 2048, 40 if refine else 18,
                       visit_transmission=transmission)
    size = STATIONS * TILE.rows
    cal = propagate(cal_w, cal_x).real.reshape(len(cal_x), -1, size)
    truth = (cal_x @ cal_w.T).reshape(cal.shape)
    gains = np.repeat(np.sum(cal*truth, axis=(0, 2)) / np.sum(cal**2, axis=(0, 2)), size)
    return d, b, energy, gains, propagate


def evaluate(config, seed, *, matrices=1, vectors=2, validation=False):
    d, b, energy, gains, propagate = calibrated(config)
    rng = np.random.default_rng(seed)
    errors, signals = [], []
    phase_sse = {1: [], 3: []}
    for index in range(matrices):
        w, x = dense_case(seed, index, vectors) if validation else operands(rng, vectors)
        y = x @ w.T
        z = propagate(w, x)
        measured = observe(z, d, b, rng, 0.)
        result = np.clip(gains * measured + rng.normal(0, d.output_field_error, measured.shape),
                         -d.clip, d.clip)
        errors.append(float(np.sum((result-y)**2) / len(result)))
        signals.append(float(np.sum(y**2)))
        if validation:
            for phase, sums in phase_sse.items():
                charge = observe(z, d, b, rng, phase)
                emitted = np.clip(gains*charge+rng.normal(0, d.output_field_error, charge.shape),
                                  -d.clip, d.clip)
                sums.append(np.sum((emitted-y)**2)/len(emitted))
            if index == 0:
                refinement = float(np.linalg.norm(propagate(w,x[:1],True)-z[:1])/np.linalg.norm(y[:1]))
    result = dict(architecture="SFG real weights, four laps of eight sections",
                regime=f"real rows, {config['slope']}x SFG at 80 ps",
                universal=True, boundary="isolated", rate_gvec_s=1., energy_fj_mac=float(energy),
                rms=sqrt(sum(errors)/sum(signals)), rms_worst=float(np.sqrt(np.max(np.divide(errors,signals)))),
                guides=8, parts={"nonlinear_guides":8,"pump_ports":8,"pump_idler_separators":8,
                                 "idler_sorters":8,"balanced_receivers":32,"feedback_switches":1,
                                 "return_delays":1,"hold_cells":872,"output_modulators":128,
                                 "input_modulators":128,"input_output_demux_mux":4,
                                 "simultaneously_addressed_pump_tones":8*512},
                feasible=True, precision_basis="propagation", matrix_count=matrices,
                visits=32, teeth=512, pump_pitch_ghz=12.5, pump_span_thz=6.3875,
                input_pitch_ghz=50., output_pitch_ghz=50., packet_ps=80., clip=d.clip,
                aligned_error_floor=max(0.,1-d.clip/sqrt(N)),
                notes="One 3.25 ns data ring; 0.2 dB/section and 0.2 dB extra/return. "
                      "Fixed lap gains; fresh pre-encoded optical weights, ideal phase matching and mode sorting.")
    if validation:
        result.update(refinement=refinement, panel="shared dense_case", vectors_per_matrix=vectors,
                      rms_per_matrix=list(np.sqrt(np.divide(errors,signals))))
        for phase, sums in phase_sse.items():
            result[f"phase_{phase}deg_rms"] = sqrt(sum(sums)/sum(signals))
    return result


def validate(config, seed):
    return evaluate(config, seed, matrices=8, vectors=12, validation=True)


def challenge(config, seed):
    d, _, _, gains, propagate = calibrated(config)
    cases = challenge_cases(seed)
    # Real input signs cannot undo the whole complex chirp, but can put a
    # majority of the field on one temporal sample. The exact output is 10/sqrt(128).
    chirp_signs = np.where(np.cos(np.pi*np.arange(N)**2/N) >= 0, 1., -1.)
    pattern = np.ones(N)
    pattern[:N//2-5] = -1.
    row = chirp_signs * pattern / sqrt(N)
    cases["inrange_crest"] = (np.tile(row, (N,1)), chirp_signs[None,:])
    cases["full_range"] = (np.ones((N,N))/sqrt(N), np.full((1,N),sqrt(3)))
    stats = {}
    for name, (w,x) in cases.items():
        expected = x@w.T
        output = np.clip(gains*propagate(w,x,True).real,-d.clip,d.clip)
        stats[name] = dict(deterministic_rms=float(np.linalg.norm(output-expected)/np.linalg.norm(expected)),
                           target_peak=float(np.max(abs(expected))),
                           emitted_peak=float(np.max(abs(output))),
                           absolute_rms=float(np.sqrt(np.mean((output-expected)**2))))
    return stats
