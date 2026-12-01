"""Finite-packet three-wave check of the stored full-slot circular proposal.

Accept a native T-long field. A 50:50 splitter, T-delay and ideal time mux
produce two consecutive equal copies at the mixer. Delaying data relative to
the stored idler advances the idler by T/N in the data packet's frame.
All waves have flat phase matching and flat recirculation loss across the
simulated bands. The final mode selector, frequency shifts, gain and comb
remultiplexer are ideal. No field or gain is fitted to a test output.
"""
import argparse
import json
from math import log10, sqrt

import numpy as np

from recirculating_circular import DATA_HOP_DB, IDLER_HOP_DB, PUMP_WALL_EFFICIENCY, program
from sfg_system import COUPLING, mix, to_time
from two_beam_mvm import PUMP_PHOTON_FJ


PORT_PHOTONS = 60_000.


def propagate(weights, inputs, slope, samples_per_tooth, steps, *, weak=False, guard=True):
    """Return the complex field in native units and the applied ideal gain."""
    n = len(weights)
    samples = samples_per_tooth * n
    pumps, start = program(weights)
    # Dedicate the full 10 fJ/MAC target to pump delivery at 25% efficiency.
    # The pulse is two periods long. Actual phase distributions integrate to
    # twice the spectral energy exactly, independent of peak-to-average ratio.
    total_pump_pj = .010 * n**2 * PUMP_WALL_EFFICIENCY
    pump_scale = sqrt(1000 * total_pump_pj / (2 * PUMP_PHOTON_FJ * np.sum(abs(pumps)**2)))
    # The archived coupling is per sqrt(pump photon) in one Fourier period.
    field_conversion = COUPLING * sqrt(slope) * pump_scale
    restore = 2 / field_conversion
    data = np.tile(to_time(inputs, samples), (1, 2)) * sqrt(PORT_PHOTONS / 2)
    if not guard:
        data[:, samples:] = 0
    idler = np.zeros_like(data)
    active = sqrt(slope)
    for visit, coefficients in enumerate(pumps):
        pump = np.tile(to_time(coefficients, samples), 2) * pump_scale
        if weak:
            idler += COUPLING * active * pump * data
        else:
            resolution = steps
            while True:
                try:
                    transmitted, generated = mix(data * active, pump * active, idler * active, resolution)
                    break
                except AssertionError:
                    if resolution >= 128:
                        raise
                    resolution *= 2
            data, idler = transmitted / active, generated / active
        if visit + 1 < n:
            data *= 10**(-DATA_HOP_DB / 20)
            shift = samples_per_tooth
            # The early-arriving end of this finite packet leaves the window.
            # Zero fill is essential: a circular shift creates nonexistent light.
            idler = np.pad(idler[:, shift:], ((0, 0), (0, shift)))
            idler *= 10**(-IDLER_HOP_DB / 20)
    raw = np.fft.fft(idler[:, :samples], axis=-1)[:, :2*n-1] / samples
    raw *= np.exp(2j * np.pi * (1-start) * np.arange(2*n-1) / n)
    folded = raw[:, :n].copy()
    folded[:, :-1] += raw[:, n:]
    native = folded * (restore / sqrt(2 * PORT_PHOTONS))
    return native, 20 * log10(restore)


def relative(actual, target):
    return float(np.linalg.norm(actual-target) / np.linalg.norm(target))


def stats(output, target):
    # Programmed zeros and unused field quadratures may not contribute to the
    # signed projection. This finite probe panel does not bound all possible loads.
    gains = np.sum((target.conj()*output).real, axis=0) / np.sum(abs(target)**2, axis=0)
    return dict(relative_complex_error=relative(output, target),
                worst_tooth_signed_field_gain=float(np.min(gains)),
                min_tooth_power_gain_db=(20 * log10(np.min(gains)) if min(gains)>0 else None),
                relative_imaginary_field=float(np.linalg.norm(output.imag) / np.linalg.norm(target)))


def stress(n, seed=271828, vectors=6, slope=4.):
    rng = np.random.default_rng(np.random.SeedSequence([seed, n]))
    first, second = rng.normal(size=(2, n, n))
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    second /= np.linalg.norm(second, axis=1, keepdims=True)
    inputs = rng.uniform(-sqrt(3), sqrt(3), size=(vectors, n))
    y = inputs @ first.T
    weak, _ = propagate(first, inputs, slope, 8, 8, weak=True)
    np.testing.assert_allclose(weak, y, atol=2e-11, rtol=2e-11)
    no_guard, _ = propagate(first, inputs, slope, 8, 8, weak=True, guard=False)
    received, gain1 = propagate(first, inputs, slope, 8, 8)
    cascaded, gain2 = propagate(second, received, slope, 8, 8)
    refined, _ = propagate(first, inputs[:1], slope, 16, 16)
    return dict(width=n, seed=seed, probes=vectors, slope_multiple=slope,
                native_pitch_ghz=25., native_packet_ps=40., internal_packet_ps=80.,
                assumed_port_photons_per_unit=PORT_PHOTONS,
                pump_at_guide_pj=.010*n**2*PUMP_WALL_EFFICIENCY,
                applied_ideal_output_gains_db=[gain1, gain2],
                phase_insensitive_amp_excess_field_rms_floor_by_stage=[
                    sqrt(max(0., 10**(gain/10)-1) / (2*PORT_PHOTONS)) for gain in (gain1, gain2)],
                weak_one_stage_complex_rms=relative(weak, y),
                weak_no_data_guard_complex_rms=relative(no_guard, y),
                single_stage=stats(received, y), two_stages=stats(cascaded, y @ second.T),
                refinement_error_relative_to_target=float(
                    np.linalg.norm(refined-received[:1]) / np.linalg.norm(y[:1])),
                boundary="Deterministic two-period packets, flat broadband mixer and loop, ideal "
                         "band restoration and noiseless shared gain. The restored complex modal "
                         "field feeds the next T-long input and its optical splitter. No test "
                         "gain fit. Finite-aperture translation and sorting leakage, amplifier "
                         "compression, ASE, phase drift and jitter are unmodeled.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[8, 24, 48])
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--slope", type=float, default=4.)
    args = parser.parse_args()
    if min(args.widths) < 2 or not np.isfinite(args.slope) or args.slope <= 0:
        parser.error("Use widths of at least two and a finite positive slope.")
    print(json.dumps([stress(width, args.seed, slope=args.slope) for width in args.widths],
                     indent=2, allow_nan=False))
