"""Frequency-packed independent SFG row projections, full electrical budget and field check.

Run python3 models/multirow_energy.py, optionally with --propagate (NumPy/SciPy).
"""
import argparse
from dataclasses import dataclass, replace
from math import exp, log, sqrt

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from sfg_system import (COUPLING, Design, N, OUTPUT_PHOTON_FJ, PUMP_FJ, Q,
                        SIGNAL_PHOTON_FJ, budget as coded_budget, mix,
                        to_spectrum, to_time)


@dataclass(frozen=True)
class Tile:
    rows: int
    cols: int
    group: int                 # full rows per copy, across group/rows visits
    spacing_ghz: float = 25.0
    dimension: int = N

    def __post_init__(self):
        if (self.dimension <= 0 or self.rows <= 0 or self.cols <= 0 or self.group <= 0 or
                self.dimension % self.cols or self.dimension % self.group or self.group % self.rows or self.spacing_ghz <= 0):
            raise ValueError("Tile sizes must divide the matrix and row group.")

    @property
    def visits(self):
        return self.group // self.rows

    @property
    def strips(self):
        return self.dimension // self.cols

    @property
    def bandwidth_thz(self):
        return (self.rows * self.cols - 1) * self.spacing_ghz / 1000

    @property
    def addresses(self):
        # Input i, captured idler rows k_r, independent pump tooth k_r - i.
        return self.outputs[:, None] - self.inputs

    @property
    def inputs(self):
        return np.arange(self.cols)

    @property
    def outputs(self):
        return self.cols * np.arange(self.rows)


@dataclass(frozen=True)
class Result:
    transfer: float
    signal: float
    reference: float
    port_photons: float
    pump: float
    regen: float
    lo: float
    electronic: float
    initial: float

    @property
    def total(self):
        return self.pump + self.regen + self.lo + self.electronic + self.initial


def input_transmissions(t, d, visit_transmission):
    """Power at each visit relative to the first, before nonlinear depletion."""
    if visit_transmission is None:
        return 10**(-d.hop_db * np.arange(t.visits) / 10)
    values = np.asarray(visit_transmission, dtype=float)
    if (values.shape != (t.visits,) or values[0] != 1 or
            not np.all(np.isfinite(values) & (values > 0)) or np.any(np.diff(values) > 0)):
        raise ValueError("Supply the cumulative passive transmission into each visit, starting at 1.")
    return values


def budget(t, d, isolated=False, quadrature_load=1., visit_transmission=None, input_headroom=None):
    """Optimize stage brightness and pump energy for this tile's physical schedule."""
    n = t.dimension
    if quadrature_load <= 0:
        raise ValueError("Optical signal load must be positive.")
    powers = input_transmissions(t, d, visit_transmission)
    weight_cost = np.mean(1 / powers) / (
        n * (Q / PUMP_FJ) * d.slope_ratio * d.weight_efficiency)
    carrier_cost = (t.strips * SIGNAL_PHOTON_FJ * d.clip**2 /
                    (d.output_transmission * d.laser_efficiency * t.group *
                     d.input_transmission * d.collection))
    # The isolated MVM also emits the initial input (one extra carrier rail).
    if input_headroom is not None and (not np.isfinite(input_headroom) or input_headroom<=0):
        raise ValueError("The launch source requires positive finite field headroom.")
    launch_power_ratio = 1. if input_headroom is None else (input_headroom/d.clip)**2
    data_cost = carrier_cost * (1 + isolated*launch_power_ratio)
    lo_cost = OUTPUT_PHOTON_FJ / (n * d.lo_efficiency)
    variance = 2*1.380649e-23*300*d.reset_cap_ff*1e-15/(1.602176634e-19)**2
    variance += d.receiver_electrons_rms**2
    rms4 = 4 * d.read_rms**2

    def allocate(log_excess_lo):
        excess_lo = exp(log_excess_lo)
        ref = (quadrature_load + excess_lo) / rms4
        signal = (ref + variance) / excess_lo
        power_transfer = sqrt(data_cost * signal / weight_cost)
        return power_transfer, ref, signal

    def cost(log_excess_lo):
        power_transfer, ref, signal = allocate(log_excess_lo)
        return weight_cost * power_transfer + data_cost * signal / power_transfer + lo_cost * ref

    fit = minimize_scalar(cost, method="bounded", bounds=(-15., 25.))
    if not fit.success:
        raise ArithmeticError("source balance failed")
    t2, ref, m = allocate(fit.x)
    port = (n / t.group) * t.strips * m / (t2 * d.input_transmission * d.collection)
    regen = carrier_cost * m / t2
    electronic = ((d.receiver_fj_per_row + d.driver_fj_per_row) / n
                  + 1000*d.control_mw/(n*n*d.gvectors_per_second)
                  + d.weight_write_fj/d.vectors_per_write)
    initial = regen*launch_power_ratio + d.driver_fj_per_row/n if isolated else 0.
    return Result(t2, m, ref, port, weight_cost*t2, regen, lo_cost*ref, electronic, initial)


def operands(rng, count, n=N):
    w = rng.normal(size=(n, n))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    x = rng.uniform(-sqrt(3), sqrt(3), (count, n))
    return w, x


def observe(z, d, b, rng, phase_degrees):
    """Independent balanced measurements of one designated quadrature on each idler."""
    signal = sqrt(b.signal) * z * np.exp(-1j * np.deg2rad(phase_degrees))
    ref = sqrt(b.reference)
    shape = (48, *signal.shape)
    delta = (rng.poisson(abs(ref + signal)**2 / 2, shape)
             - rng.poisson(abs(ref - signal)**2 / 2, shape))
    variance = 2 * 1.380649e-23 * 300 * d.reset_cap_ff * 1e-15 / (1.602176634e-19)**2
    variance += d.receiver_electrons_rms**2
    return (delta + rng.normal(0, sqrt(variance), shape)) / (2 * ref * sqrt(b.signal))


def verify_encoding(t):
    # Every pair owns an independent pump coefficient. Check via actual
    # linear convolution for all basis inputs, including the edge teeth.
    rng = np.random.default_rng(101)
    w = rng.uniform(-1, 1, (t.rows, t.cols))
    addr = t.addresses
    assert np.unique(addr).size == w.size
    pump = np.zeros(np.ptp(addr) + 1)
    pump[addr - addr.min()] = w
    actual = []
    for index in t.inputs:
        x = np.zeros(t.inputs[-1] + 1)
        x[index] = 1.
        actual.append(np.convolve(x, pump)[t.outputs - addr.min()])
    np.testing.assert_allclose(np.array(actual).T, w, atol=1e-13)


def project(t, d, b, w, x, samples, steps, chirped=True, visit_transmission=None):
    """Depleted broad mixer. Every idler starts empty and is extracted each visit."""
    if samples < 2 * (t.inputs[-1] + np.ptp(t.addresses) + 2):
        raise ValueError("Insufficient time grid for selected linear convolution.")
    scale = sqrt(t.strips * b.signal / (d.collection * b.transfer))
    slope = sqrt(d.slope_ratio)
    amplitudes = np.sqrt(input_transmissions(t, d, visit_transmission))
    z = np.zeros((len(x), len(w)), complex)
    # Fixed input and output phase conventions reduce the crest of equal-sign operands.
    # Compensating the data chirp on each pump address leaves the desired dot product real.
    data_code = np.exp(1j*np.pi*np.arange(t.cols)**2/t.cols) if chirped else np.ones(t.cols)
    row_code = np.exp(1j*np.pi*np.arange(t.rows)**2/t.rows) if chirped else np.ones(t.rows)
    # All column partials add into the same accepted projection with field
    # factor 1/sqrt(B); it appears in both signal and target normalization.
    for first_col in range(0, N, t.cols):
        cols = slice(first_col, first_col + t.cols)
        input_spectrum = np.zeros((len(x), samples), dtype=complex)
        input_spectrum[:, t.inputs] = scale * data_code * x[:, cols]
        field = to_time(input_spectrum, samples)
        for group_start in range(0, len(w), t.group):
            data = field.copy()
            for visit in range(t.visits):
                start = group_start + visit*t.rows
                rows = slice(start, start+t.rows)
                # Since the archived integrator fixes COUPLING, scaling all
                # fields by slope simulates a coupling sqrt(slope_ratio) times larger.
                pump = np.zeros(samples, complex)
                pump[t.addresses % samples] = row_code[:, None] * data_code.conj() * w[rows, cols] * sqrt(b.transfer) / (
                    amplitudes[visit] * COUPLING * slope)
                data, generated = mix(slope*data, slope*to_time(pump, samples),
                                      np.zeros_like(data), steps)
                z[:, rows] += row_code.conj()*to_spectrum(generated)[:, t.outputs] / slope
                data /= slope
                if visit + 1 < t.visits:
                    data *= amplitudes[visit + 1] / amplitudes[visit]
    return z / (scale * sqrt(b.transfer))


def test_fields(t, d, isolated, samples=1024, compare_phase=False, seed=7521):
    rng = np.random.default_rng(seed)
    b = budget(t, d, isolated)
    w = rng.normal(size=(N, N))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    x = rng.uniform(-sqrt(3), sqrt(3), (8, N))
    truth = x @ w.T
    z = project(t, d, b, w, x, samples, 24)
    refined = project(t, d, b, w[:t.group], x[:1], 2*samples, 48)
    assert np.linalg.norm(z[0, :t.group] - refined[0]) < 1e-4*np.linalg.norm(truth[0, :t.group])
    shape = (64,) + z.shape
    signal = sqrt(b.signal) * z
    ref = sqrt(b.reference)
    counts = (rng.poisson(abs(signal + ref)**2 / 2, shape)
              - rng.poisson(abs(signal - ref)**2 / 2, shape)).astype(float)
    reset_var = 2*1.380649e-23*300*d.reset_cap_ff*1e-15/(1.602176634e-19)**2
    counts += rng.normal(0, sqrt(reset_var + d.receiver_electrons_rms**2), shape)
    read = counts/(2*sqrt(b.signal*b.reference)) + rng.normal(0, d.output_field_error, shape)
    emitted = np.clip(read, -d.clip, d.clip)
    rms = lambda a: np.sqrt(np.mean(abs(a)**2))
    aligned_w = np.full((t.group, N), 1/sqrt(N))
    stress_x = np.stack((np.ones(N), (-1.)**np.arange(N)))
    aligned, null = project(t, d, b, aligned_w, stress_x, 2*samples, 48)
    print(f"  dense complex field {rms(z-truth)/rms(truth):.2%}, regenerated field "
          f"{rms(emitted-truth)/rms(truth):.2%}, clipped {np.mean(abs(read)>d.clip):.2%}; "
          f"aligned pre-read error {rms(aligned - sqrt(N))/sqrt(N):.2%}, "
          f"null pre-read absolute RMS {rms(null):.4f}")
    if compare_phase:
        unshaped = project(t, d, b, aligned_w, stress_x[:1], 2*samples, 64, chirped=False)
        print(f"  aligned with flat phases: pre-read error {rms(unshaped - sqrt(N))/sqrt(N):.2%}")
    return rms(emitted-truth)/rms(truth)


def table(d):
    print("R C group GHz, span THz, MAC/visit, unrolled guides, slope x, chain, isolated (fJ/MAC)")
    for r, c, pitch in [(1,64,50), (2,64,50), (4,32,50), (8,16,50),
                        (2,128,25), (4,64,25), (8,32,25), (4,128,12.5), (8,64,12.5)]:
        geometries = [Tile(r, c, g, pitch) for g in (16,32,64,128)]
        for slope in (1,4):
            dev = replace(d, slope_ratio=slope)
            t = min(geometries, key=lambda t: budget(t, dev, True).total)
            verify_encoding(t)
            print(f"{r:2d} {c:3d} {t.group:3d} {pitch:4g} {t.bandwidth_thz:5.3f} "
                  f"{r*c:3d} {N*N//(r*c):3d} {slope}x {budget(t,dev).total:6.2f} "
                  f"{budget(t,dev,True).total:6.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--propagate", action="store_true")
    parser.add_argument("--ensemble", action="store_true",
                        help="also stress the two headline isolated systems on eight dense matrices")
    args = parser.parse_args()
    d = Design()
    # Check the existing fully loaded single-output case against its independent optimizer.
    old = coded_budget(replace(d, scheme="single", group=16))
    np.testing.assert_allclose(budget(Tile(1,64,16,50),d).total, old.total, rtol=1e-8)
    table(d)
    # Distinct geometries expose the energy-optimal and precision-limited points.
    cases = [(Tile(4,64,32), 4., .08), (Tile(4,64,128), 4., .08),
             (Tile(8,32,128), 4., .08), (Tile(4,128,128,12.5), 4., .08),
             (Tile(4,64,64), 6., .08), (Tile(4,128,64,12.5), 4., .07)]
    for t, ratio, read_rms in cases:
        dev = replace(d, slope_ratio=ratio, read_rms=read_rms)
        featured = t.group == 64
        for isolated in ((False, True) if featured else (True,)):
            b = budget(t, dev, isolated)
            boundary = "isolated" if isolated else "chain"
            threshold = brentq(lambda k: budget(t, replace(dev, slope_ratio=k), isolated).total - 10,
                               .05, 128)
            print(f"R{t.rows} C{t.cols} G{t.group} {ratio:g}x {read_rms:.0%} RX {boundary} "
                  f"{b.total:.3f} fJ/MAC, {b.total*N*N/1000:.2f} pJ/vector; 10 fJ slope {threshold:.2f}x; "
                  f"pump {b.pump:.3f}, regen {b.regen:.3f}, LO {b.lo:.3f}, "
                  f"RX/driver/ctrl {b.electronic:.3f}, first launch/driver {b.initial:.3f}; "
                  f"power gain t² {b.transfer:.5f}, detected {b.signal:.1f}+LO {b.reference:.0f}, "
                  f"data port {b.port_photons:.0f} photons/unit tooth")
            if args.propagate:
                test_fields(t, dev, isolated, samples=2048 if t.cols*t.rows > 400 else 1024,
                            compare_phase=featured and isolated)
        if args.ensemble and featured:
            errors = [test_fields(t, dev, True, samples=2048 if t.cols == 128 else 1024, seed=seed)
                      for seed in range(7521, 7529)]
            print(f"  Eight-matrix isolated emitted RMS: mean {np.mean(errors):.2%}, "
                  f"range {min(errors):.2%} to {max(errors):.2%}")
        if featured:
            for name, stress in [
                    ("archived slope", replace(dev, slope_ratio=1.)),
                    ("20 ps reference at fixed traveling-wave coupling, slope scales as 1/duration",
                     replace(dev, slope_ratio=t.spacing_ghz/50.)),
                    ("0.5 dB/hop", replace(dev, hop_db=.5)),
                    ("lossy uniform pump shaper", replace(dev, weight_efficiency=.40*.80/9)),
                    ("0.25 Gvec/s", replace(dev, gvectors_per_second=.25))]:
                print(f"  {name}: {budget(t,stress,True).total:.2f} isolated fJ/MAC")


if __name__ == "__main__":
    main()
