"""Finite-packet stress of the grouped and single-loop SFG stages at common brightness.

Run this file from the repository root. The weak control checks the compiler
on independently supplied dense matrices. The nonlinear control propagates
the whole time-domain field and tests the same signed probes through two
independently programmed stages, with the selected fixed gain at each output.
"""
import argparse
import json
from math import sqrt

import numpy as np

from grouped_circular import best_branches, power_denominator, program
from recirculating_circular import DATA_HOP_DB, IDLER_HOP_DB, PUMP_WALL_EFFICIENCY, SLOPE_PER_PJ
from sfg_system import COUPLING, mix, to_time
from stored_circular_stress import PORT_PHOTONS, relative, stats
from two_beam_mvm import PUMP_PHOTON_FJ


def prepare(weights, branches, slope, gain):
    """Set pump coefficients for unity weak transfer using the supplied matrix only."""
    layout = program(weights, branches)
    # Each chronological pump is already pre-emphasized for both local loops.
    # Two field factors 1/sqrt(K) come from routing and two 1/sqrt(2) from
    # time expansion and the shared spectral fold. Applied gain is power gain.
    scale = 2 * branches / (sqrt(gain * slope) * COUPLING)
    pulses = [(end, pumps*scale) for end, pumps in layout]
    # Each program drives two complete Fourier periods.
    delivered_pj = sum(float(np.sum(abs(pumps)**2)) for _, pumps in pulses) * 2*PUMP_PHOTON_FJ/1000
    worst_pj = power_denominator(len(weights), branches) / (slope*SLOPE_PER_PJ*gain)
    if delivered_pj > worst_pj*(1+1e-12):
        raise ValueError("Dense program pump energy exceeded the compiler's worst-unit-row bound.")
    return pulses, delivered_pj, worst_pj


def depleted(data, pump, idler, slope, steps):
    active = sqrt(slope)
    while True:
        try:
            transmitted, generated = mix(data*active, pump*active, idler*active, steps)
            return transmitted/active, generated/active
        except AssertionError:
            if steps >= 512:
                raise
            steps *= 2


def propagate(pulses, inputs, slope, gain, samples_per_tooth, steps, *, weak=False,
              pump_interaction=None):
    """A pump_interaction callback may retain the exiting field for the same chronological slot."""
    n = inputs.shape[-1]
    samples = n*samples_per_tooth
    branches = len(pulses)
    branch_input = np.tile(to_time(inputs, samples), (1, 2))*sqrt(PORT_PHOTONS/(2*branches))
    raw_bins = np.arange(2*n-1)
    combined = np.zeros((len(inputs), len(raw_bins)), complex)
    first_end, first_pulses = pulses[0]
    start = (first_end+1-len(first_pulses)) % n
    count = 0
    for end, pump_sequence in pulses:
        data = branch_input.copy()
        idler = np.zeros_like(data)
        for index, spectrum in enumerate(pump_sequence):
            pump = np.tile(to_time(spectrum, samples), 2)
            if weak:
                idler += COUPLING*sqrt(slope)*data*pump
            elif pump_interaction is not None:
                data, idler = pump_interaction(count+index, data, pump, idler, slope, steps)
            else:
                data, idler = depleted(data, pump, idler, slope, steps)
            if index+1 < len(pump_sequence):
                data *= 10**(-DATA_HOP_DB/20)
                # The early tail runs out of the finite window. Each
                # relative shift between visits is T/N regardless of branch.
                idler = np.pad(idler[:, samples_per_tooth:], ((0, 0), (0, samples_per_tooth)))
                idler *= 10**(-IDLER_HOP_DB/20)
        # Starting a T-long window this late supplies the branch-dependent
        # phase ramp. Its end is still inside all shifted input replicas.
        count += len(pump_sequence)
        assert (start+count-1) % n == end % n
        offset = (n-count)*samples_per_tooth
        raw = np.fft.fft(idler[:, offset:offset+samples], axis=-1)[:, :len(raw_bins)]/samples
        combined += raw/sqrt(branches)
    combined *= np.exp((2j*np.pi*(1-start)/n)*raw_bins)
    folded = combined[:, :n].copy()
    folded[:, :-1] += combined[:, n:]
    return folded*sqrt(gain/(2*PORT_PHOTONS))


def sampled_noise(rng, shape, gain):
    quadrature_rms = sqrt((gain-1)/(2*PORT_PHOTONS))
    return quadrature_rms*(rng.normal(size=shape) + 1j*rng.normal(size=shape))


def stress(n, seed, slope, gain_db, vectors=6):
    gain = 10**(gain_db/10)
    rng = np.random.default_rng(np.random.SeedSequence([seed, n]))
    first, second = rng.normal(size=(2, n, n))
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    second /= np.linalg.norm(second, axis=1, keepdims=True)
    inputs = rng.uniform(-sqrt(3), sqrt(3), (vectors, n))
    desired = inputs @ first.T
    desired_pair = desired @ second.T
    # Paired noise across designs; experimental Monte Carlo on six probes
    # per stage, distinct random noise in each output port and each stage.
    noise_rng = np.random.default_rng(np.random.SeedSequence([seed, n, 173]))
    noise1 = sampled_noise(noise_rng, desired.shape, gain)
    noise2 = sampled_noise(noise_rng, desired_pair.shape, gain)
    selected = best_branches(n)
    cases = []
    for branches in sorted({1, selected}):
        p1, e1, worst = prepare(first, branches, slope, gain)
        p2, e2, _ = prepare(second, branches, slope, gain)
        weak = propagate(p1, inputs, slope, gain, 8, 8, weak=True)
        np.testing.assert_allclose(weak, desired, atol=2e-11, rtol=2e-11)
        actual = propagate(p1, inputs, slope, gain, 8, 8)
        pair = propagate(p2, np.vstack((actual, actual+noise1)), slope, gain, 8, 8)
        clean_pair, noisy_pair = np.split(pair, 2)
        noisy_pair += noise2
        refined = propagate(p1, inputs[:1], slope, gain, 16, 16)
        variance = (gain-1)/(2*PORT_PHOTONS)
        expected_first_squared_error = np.sum((actual.real-desired)**2)+desired.size*variance
        expected_first_complex_error = np.sum(abs(actual-desired)**2)+2*desired.size*variance
        cases.append(dict(
            branches=branches, weak_field_error=relative(weak, desired),
            delivered_pump_pj_by_dense_stage=[e1, e2], worst_unit_row_delivered_pump_pj=worst,
            dense_pump_wall_fj_mac=[1000*e/(n*n*PUMP_WALL_EFFICIENCY) for e in (e1,e2)],
            deterministic_first=stats(actual, desired), deterministic_pair=stats(clean_pair, desired_pair),
            min_noise_quadrature_rms_per_stage_native_units=sqrt(variance),
            ideal_linear_pair_amp_only_noise_rms_native_units=sqrt(2*variance),
            expected_first_relative_signed_rms_including_minimum_amp_noise=float(
                sqrt(expected_first_squared_error/np.sum(desired**2))),
            expected_first_relative_complex_rms_including_minimum_amp_noise=float(
                sqrt(expected_first_complex_error/np.sum(desired**2))),
            sampled_noise_first_relative_signed_error=relative((actual+noise1).real, desired),
            sampled_noise_pair_relative_signed_error=relative(noisy_pair.real, desired_pair),
            sampled_noise_pair_relative_complex_error=relative(noisy_pair, desired_pair),
            first_probe_refinement_relative_to_target=float(np.linalg.norm(refined-actual[:1])
                                                          / np.linalg.norm(desired[:1])),
        ))
    return dict(width=n, selected_branches=selected, deterministic_vector_probes=vectors, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[8,16,24,48,64])
    parser.add_argument("--seed", type=int, default=261126)
    parser.add_argument("--slope", type=float, default=4.)
    parser.add_argument("--gain-db", type=float, default=20.)
    parser.add_argument("--sensitivity-widths", type=int, nargs="*", default=[8,16,24,48,64])
    parser.add_argument("--sensitivity-gains-db", type=float, nargs="*", default=[24.,26.,28.,30.])
    args = parser.parse_args()
    if (min(args.widths+args.sensitivity_widths) < 2 or not np.isfinite(args.slope) or args.slope <= 0
            or any(not np.isfinite(db) or db < 0 for db in [args.gain_db,*args.sensitivity_gains_db])):
        parser.error("Require widths >=2, positive finite slope, and finite nonnegative gain in dB.")
    print(json.dumps(dict(seed=args.seed, slope_multiple=args.slope, ideal_output_gain_db=args.gain_db,
        input_photons_per_unit=PORT_PHOTONS, pitch_ghz=25., native_packet_ps=40.,
        internal_packet_ps=80., deterministic_error_metric="relative complex-field RMS",
        noise_metric="Independent circular Gaussian amplifier excess noise on each tooth after "
        "each output restoration. A paired six-vector sample reports relative signed RMS after "
        "propagating noisy complex fields through the second nonlinear stage. The analytical "
        "10% amplifier noise allowance is per signed quadrature per stage at fixed brightness.",
        boundary="Same two dense matrices and signed probes as the preceding round. No fitted "
        "output gain. Flat broadband conversion, ideal branch synchronization, extraction, "
        "translation and frequency sorting. Amplifier compression, dispersive phase, "
        "in-guide stochastic noise and shot noise are unmodeled.",
        widths=[stress(n, args.seed, args.slope, args.gain_db) for n in args.widths],
        hypothetical_amplifier_sensitivity=[dict(ideal_output_gain_db=db, widths=[
            stress(n, args.seed, args.slope, db) for n in args.sensitivity_widths
        ]) for db in args.sensitivity_gains_db]),
        indent=2, allow_nan=False))
