"""End-to-end weak SFG budget and finite 20 ps propagation comparison.

Run python models/sfg_system.py, optionally with --propagate (NumPy and SciPy).
Numbers are per signed-real MAC. See design/sfg.md for the optical interfaces.
"""

import argparse
from dataclasses import dataclass, replace
from math import erfc, exp, log, pi, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize_scalar

ARCHIVE = Path(__file__).resolve().parents[1] / "archive/2026-11-25-mvm/notes"
sys.path.insert(0, str(ARCHIVE))
from two_beam_mvm import N, OUTPUT_PHOTON_FJ, PUMP_FJ, Q, SIGNAL_PHOTON_FJ
from two_output_mvm import encode_row_pair, source_budget, verify_matrix
from paired_hankel_stress import COUPLING, mix, to_spectrum, to_time


@dataclass(frozen=True)
class Design:
    scheme: str = "coded"
    group: int = 16
    slope_ratio: float = 1.0  # relative to De's matched-mode conversion/pump joule
    hop_db: float = .2
    clip: float = 3.0  # full-scale field / rms ideal component
    laser_efficiency: float = .4
    output_transmission: float = .8  # mux, modulator excess loss, package
    input_transmission: float = .85  # excess loss before reused data groups
    collection: float = .8
    weight_efficiency: float = .25
    lo_efficiency: float = .25
    read_rms: float = .08
    reset_cap_ff: float = 2.
    receiver_electrons_rms: float = 10.  # additional input-referred noise
    output_field_error: float = .02  # aggregate residual amplitude-setting RMS
    receiver_fj_per_row: float = 120.
    driver_fj_per_row: float = 60.  # includes sample/hold and analog predistortion
    control_mw: float = 5.
    gvectors_per_second: float = 1.0
    weight_write_fj: float = 0.  # per independently programmed real weight
    vectors_per_write: int = 1


@dataclass(frozen=True)
class Budget:
    transfer: float
    detected: float
    lo_detected: float
    port_photons_per_tooth: float
    pump: float
    regen: float
    lo: float
    receiver: float
    driver: float
    control: float
    programming: float

    @property
    def total(self):
        return (self.pump + self.regen + self.lo + self.receiver +
                self.driver + self.control + self.programming)

    @property
    def port_pj(self):
        return self.port_photons_per_tooth * N * SIGNAL_PHOTON_FJ / 1000


def budget(d):
    if d.scheme not in ("coded", "single") or N % d.group or d.group < 1:
        raise ValueError("Use a supported schedule and a group size that divides 128.")
    if d.scheme == "coded" and d.group % 2:
        raise ValueError("Paired rows require an even group.")
    if min(d.slope_ratio, d.read_rms, d.gvectors_per_second, d.vectors_per_write) <= 0:
        raise ValueError("Slope, readout RMS, throughput and reuse must be positive.")
    transmission = 10**(-d.hop_db/10)
    weight_cost = sum(transmission**(-i) for i in range(d.group)) / d.group
    weight_cost /= (Q/PUMP_FJ) * d.slope_ratio * d.weight_efficiency * N
    if d.scheme == "coded":
        weight_cost /= 1 + transmission

    # A full-scale carrier in every MZM lane is charged even for a zero output.
    source_eff = d.laser_efficiency*d.output_transmission / d.clip**2
    data_cost = 2*SIGNAL_PHOTON_FJ/(d.group*d.collection*d.input_transmission*source_eff)
    lo_cost = OUTPUT_PHOTON_FJ/(N*d.lo_efficiency)
    variance = 2*1.380649e-23*300*d.reset_cap_ff*1e-15/(1.602176634e-19)**2
    variance += d.receiver_electrons_rms**2
    r4 = 4*d.read_rms**2

    def allocate(t2):
        a = data_cost/t2
        lo = (1 + sqrt(a/lo_cost * (1+r4*variance))) / r4
        m = (lo + variance) / (r4*lo - 1)
        return a*m, weight_cost*t2, lo_cost*lo, m, lo

    fit = minimize_scalar(lambda z: sum(allocate(exp(z))[:3]), method="bounded",
                          bounds=(log(1e-8), log(.02)), options={"xatol": 1e-12})
    assert fit.success
    t2 = exp(fit.x)
    regen, pump, lo, detected, lo_detected = allocate(t2)
    photons = (N/d.group) * 2*detected/(t2*d.collection*d.input_transmission)
    return Budget(t2, detected, lo_detected, photons, pump, regen, lo,
                  d.receiver_fj_per_row/N, d.driver_fj_per_row/N,
                  1e3*d.control_mw/(d.gvectors_per_second*N*N),
                  d.weight_write_fj/d.vectors_per_write)


def component_clip_rms(clip):
    """E[(clip(Y)-Y)^2]^0.5 for a standard normal component."""
    return sqrt((1+clip**2)*erfc(clip/sqrt(2)) -
                2*clip*exp(-clip**2/2)/sqrt(2*pi))


def project_group(d, matrix, inputs, delay_ps, samples, steps):
    """One group of finite rectangular symbols. All fields use sqrt(photons).

    Pumps and data overlap for the complete symbol; all bins can interact.
    Apply an ideal two-mode projector to the first idler, then either a
    delay-matched 0/pi section or a common physical delay between the visits.
    Integrate homodyne over the synchronized final symbol.
    """
    b = budget(d)
    data_scale = sqrt(2*b.detected/(d.collection*b.transfer))
    slope_field = sqrt(d.slope_ratio)
    hop = 10**(-d.hop_db/20)
    width = N//2
    target = np.zeros((len(inputs), d.group), complex)

    def propagate(data, weights, idler):
        # Scale the fields to reuse the archived trilinear integrator at a
        # new coupling constant; it checks both Manley-Rowe invariants.
        data, idler = mix(data*slope_field, weights*slope_field,
                          idler*slope_field, steps)
        return data/slope_field, idler/slope_field

    for tile in (slice(0, width), slice(width, N)):
        spectrum = np.zeros((len(inputs), samples), complex)
        spectrum[:, (-np.arange(width)) % samples] = data_scale*inputs[:, tile]
        data = to_time(spectrum, samples)
        stride = 1 if d.scheme == "single" else 2
        for row in range(0, d.group, stride):
            pump_scale = sqrt(b.transfer)/(hop**(row+stride-1)*COUPLING*slope_field)
            if stride == 1:
                data, idler = propagate(data, pump_scale*to_time(matrix[row, tile], samples),
                                        np.zeros_like(data))
                target[:, row] += to_spectrum(idler)[:, 0]
            else:
                first, second = encode_row_pair(matrix[row, tile], matrix[row+1, tile])
                data, idler = propagate(data, pump_scale*to_time(first, samples),
                                        np.zeros_like(data))
                selected = to_spectrum(idler)[:, :2].copy()
                if delay_ps:
                    # Carrier phase is aligned at output bin 0. The upper
                    # bin acquires -pi at 10 ps. No circular wrap of the pulse.
                    shift = round(delay_ps/20*samples)
                    idler = np.zeros_like(data)
                    idler[:, shift:] = to_time(selected, samples)[:, :samples-shift]
                else:
                    selected[:, 1] *= -1
                    idler = to_time(selected, samples)
                data, idler = propagate(hop*data, pump_scale*to_time(second, samples),
                                        hop*idler)
                target[:, row:row+2] += to_spectrum(idler)[:, :2]
            data *= hop
    # Two equal tile-combiner amplitudes enter both target and normalization.
    return target/(data_scale*sqrt(b.transfer))


def print_physics(d):
    rng = np.random.default_rng(32)
    dense = rng.normal(size=(d.group, N))
    dense /= np.linalg.norm(dense, axis=1, keepdims=True)
    positive = np.full_like(dense, 1/sqrt(N))
    white = rng.normal(size=(12, N))
    white *= sqrt(N)/np.linalg.norm(white, axis=1, keepdims=True)
    for scheme, delay in (("single", 0.), ("coded", 0.), ("coded", 10.)):
        case = replace(d, scheme=scheme)
        # For an aligned positive state the quadratic nonlinearity can broaden
        # the optical spectrum significantly. Refine its discretization.
        for name, matrix, inputs in (("dense", dense, white), ("aligned", positive, np.ones((1, N)))):
            truth = inputs @ matrix.T
            result = project_group(case, matrix, inputs, delay, 512, 24)
            refined = project_group(case, matrix, inputs[:1], delay, 1024, 48)
            relative = np.linalg.norm(result-truth)/np.linalg.norm(truth)
            real = np.linalg.norm(result.real-truth)/np.linalg.norm(truth)
            refinement = np.linalg.norm(result[:1]-refined)/np.linalg.norm(truth[:1])
            assert refinement < .002, "Refine time resolution or propagation steps."
            print(f"{name:>7} {scheme:>6} delay {delay:2.0f} ps: real {real:7.3%}, "
                  f"complex {relative:7.3%}, refinement {refinement:.3%}")


def full_comb_check(d):
    """Dense matrix, 12 signed in-range inputs, 64 receiver draws per result."""
    rng = np.random.default_rng(121)
    matrix = rng.normal(size=(N, N))
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    inputs = rng.normal(size=(12, N))
    inputs *= sqrt(N)/np.linalg.norm(inputs, axis=1, keepdims=True)
    inputs = np.clip(inputs, -d.clip, d.clip)
    truth = inputs @ matrix.T
    blocks = [project_group(d, matrix[i:i+d.group], inputs, 0., 512, 24)
              for i in range(0, N, d.group)]
    z = np.concatenate(blocks, axis=1)
    b = budget(d)
    lo_field = sqrt(b.lo_detected)
    signal = sqrt(b.detected)*z
    shape = (64,) + z.shape
    plus = rng.poisson(abs(lo_field + signal)**2/2, size=shape)
    minus = rng.poisson(abs(lo_field - signal)**2/2, size=shape)
    reset = 2*1.380649e-23*300*d.reset_cap_ff*1e-15/(1.602176634e-19)**2
    charge_noise = rng.normal(0, sqrt(reset+d.receiver_electrons_rms**2), size=shape)
    estimate = (plus - minus + charge_noise)/(2*sqrt(b.detected*b.lo_detected))
    estimate += rng.normal(0, d.output_field_error, size=shape)
    regenerated = np.clip(estimate, -d.clip, d.clip)
    rms = lambda x: sqrt(np.mean(abs(x)**2))
    print(f"128x128, 12 inputs, G={d.group}, {d.hop_db:g} dB, {d.slope_ratio:g}x, equal delay: coherent "
          f"{rms(z-truth)/rms(truth):.3%}, output mean-field RMS error with "
          f"electronics, noise and clipping {rms(regenerated-truth)/rms(truth):.3%}; "
          f"clipped fraction {np.mean(abs(estimate)>d.clip):.3%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--propagate", action="store_true", help="also run the finite packet stress comparison")
    args = parser.parse_args()
    d = Design()
    rng = np.random.default_rng(24)
    verify_matrix(rng.normal(size=(N, N)))
    verify_matrix(np.eye(N))
    # Recover the published source-only arithmetic at its own boundary.
    for scheme in ("single", "coded"):
        ideal = replace(d, scheme=scheme, clip=1., output_transmission=1., input_transmission=1.,
                        read_rms=.1, reset_cap_ff=0., receiver_electrons_rms=0.)
        b = budget(ideal)
        np.testing.assert_allclose(b.regen+b.pump+b.lo, source_budget(scheme, d.group)[0], rtol=1e-8)

    print("case, G, slope, t^2, m, useful port pJ, pump, regen, LO, electronics+control, fJ/MAC, pJ/vector")
    cases = [("single", replace(d, scheme="single")), ("coded", d),
             ("coded 32", replace(d, group=32)), ("coded 4x", replace(d, slope_ratio=4)),
             ("coded 32 4x", replace(d, group=32, slope_ratio=4)),
             ("coded 16x", replace(d, slope_ratio=16)), ("coded 32 16x", replace(d, group=32, slope_ratio=16)),
             ("low pump eff", replace(d, slope_ratio=16, weight_efficiency=.4*.8/9)),
             ("0.05 dB hops", replace(d, group=128, hop_db=.05))]
    for label, case in cases:
        b = budget(case)
        print(f"{label:>12}, {case.group}, {case.slope_ratio:g}, {b.transfer:.7f}, "
              f"{b.detected:.2f}, {b.port_pj:.2f}, {b.pump:.3f}, {b.regen:.3f}, {b.lo:.3f}, "
              f"{b.receiver+b.driver+b.control+b.programming:.3f}, {b.total:.3f}, {b.total*N*N/1000:.2f}")
    for group in (8, 16, 32, 64):
        base = replace(d, group=group)
        lo, hi = 1., 1024.
        for _ in range(48):
            mid = sqrt(lo*hi)
            if budget(replace(base, slope_ratio=mid)).total < 10:
                hi = mid
            else:
                lo = mid
        print(f"Coded G={group} useful-slope multiplier at 10 fJ/MAC: {hi:.3f}x")
    print(f"Gaussian clipping RMS at +/-{d.clip:g}: {component_clip_rms(d.clip):.3%}")
    if args.propagate:
        print("Propagation at the 1x and 16x useful-slope settings (one group, before regeneration)")
        for slope in (1., 16.):
            print(f"Slope {slope:g}x")
            print_physics(replace(d, slope_ratio=slope))
        full_comb_check(replace(d, slope_ratio=16))
        full_comb_check(replace(d, group=32, slope_ratio=4))
        full_comb_check(replace(d, group=128, hop_db=.05))


if __name__ == "__main__":
    main()
