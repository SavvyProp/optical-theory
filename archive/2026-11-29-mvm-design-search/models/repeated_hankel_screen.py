"""Replay the archived serial, conjugating Hankel loop at native comb width.

The native-width controls start from supplied factors. At width eight, an
additional bounded inverse program fits two independently supplied matrices.
The historical power budget uses its own pump powers and packet.
"""
import argparse
import json
from math import isfinite, log10
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import least_squares

from native_gain import assess_native_gain

ARCHIVE = Path(__file__).resolve().parents[1] / "archive/2026-11-25-mvm/notes"
# Archived sources import siblings by their bare names.
sys.path.insert(0, str(ARCHIVE))
try:
    from hankel_displacement_energy import DC, ETA, LASER, MEMORY_COST, REFERENCE_PS, SLOT_PS, SOA
    from hankel_product_energy import budget
    from hankel_product_viability import initial_factors
finally:
    sys.path.remove(str(ARCHIVE))


def _program(width, depth, seed):
    # Use the archive's 5%-perturbed factors to define a signed real target.
    taps = initial_factors(seed, width=width, depth=depth)["perturbed"]
    indices = np.add.outer(np.arange(width), np.arange(width))
    target = np.eye(width)
    for factor in taps:
        target = factor[indices] @ target
    # Give adjacent *logical* factors cancelling scalar phases. Their dense
    # product is unchanged, but the idler between the two visits is complex.
    theta = np.random.default_rng(seed+2).uniform(-np.pi, np.pi, depth//2)
    phases = np.column_stack((theta, -theta)).ravel()
    physical = taps * np.exp(1j*phases[:, None])
    # Each later conjugating visit conjugates the preceding pump again. Pre-
    # conjugate the even-indexed programmed pumps for a linear, even-depth map.
    physical[::2] = physical[::2].conj()
    return physical, target


def _propagate(pumps, fields):
    """Selected idler becomes the next input; include Q on every visit."""
    width = fields.shape[0]
    samples = 1 << (3*width-3).bit_length()
    for taps in pumps:
        pulse = np.fft.ifft(fields, n=samples, axis=0)
        pump = np.fft.ifft(taps, n=samples) * samples
        fields = np.fft.fft(pump[:, None] * pulse.conj(), axis=0)[:width]
    return fields


def _depth(width):
    generic_depth = width//2+1
    return generic_depth + generic_depth % 2


def _planted_programs(width, seed):
    seeds = np.random.SeedSequence([seed, width]).generate_state(2)
    return tuple(_program(width, _depth(width), int(s)) for s in seeds)


def planted_targets(width, seed):
    """The same two factor-generated targets used by the native-width control."""
    return tuple(target for _, target in _planted_programs(width, seed))


def _fit_supplied(target, seed):
    """Bounded real inverse programming at the small matched width."""
    n = len(target)
    depth, teeth = _depth(n), 2*n-1
    index = np.add.outer(np.arange(n), np.arange(n))
    basis = np.eye(teeth)[index].transpose(2, 0, 1)

    def residual(flat):
        product = np.eye(n)
        for mat in flat.reshape(depth, teeth)[:, index]:
            product = mat @ product
        return (product - target).ravel()

    def jacobian(flat):
        mats = flat.reshape(depth, teeth)[:, index]
        right = [np.eye(n)]
        for mat in mats:
            right.append(mat @ right[-1])
        # One derivative per tap: all later factors × H(unit tap) × all earlier factors.
        left = np.eye(n)
        jac = np.empty((n*n, flat.size))
        for k in reversed(range(depth)):
            jac[:, k*teeth:(k+1)*teeth] = (left @ basis @ right[k]).reshape(teeth, n*n).T
            left = left @ mats[k]
        return jac

    start = initial_factors(seed, width=n, depth=depth)["perturbed"].ravel()
    fit = least_squares(residual, start, jac=jacobian, bounds=(-2., 2.), method="trf",
                        max_nfev=200, ftol=None, xtol=2e-13, gtol=2e-13)
    taps = fit.x.reshape(depth, teeth)
    matrices = taps[:, index]
    trajectory = np.eye(n)
    peak_gain = 0.
    for mat in matrices:
        trajectory = mat @ trajectory
        peak_gain = max(peak_gain, float(np.linalg.norm(trajectory, ord=2)))
    cond = float(np.max(np.linalg.cond(matrices)))
    # With fixed total weight power, H_phys = sqrt(ETA) H(taps) / ||taps||.
    # These scalar gains restore the programmed factors in their fitted gauge.
    gain_db = 10*np.log10(np.sum(taps*taps, axis=1)/ETA)
    return taps, dict(function_evaluations=fit.nfev, numerical_solver_exit_code=fit.status,
                      relative_dense_fit_error=float(np.linalg.norm(fit.fun)/np.linalg.norm(target)),
                      largest_abs_tap=float(np.max(np.abs(taps))),
                      worst_factor_condition_number=cond if isfinite(cond) else None,
                      largest_prefix_field_operator_norm=peak_gain,
                      max_pump_squared_tap_norm=float(np.max(np.sum(taps*taps, axis=1))),
                      weak_flat_fwm_required_factor_restoration_range_db=[float(min(gain_db)), float(max(gain_db))])


def _matched_dense_test(seed):
    n = 8
    rng = np.random.default_rng(np.random.SeedSequence([seed, n]))
    weights = rng.normal(size=(2, n, n))
    weights /= np.linalg.norm(weights, axis=2, keepdims=True)
    (a, a_fit), (b, b_fit) = (_fit_supplied(w, seed+i) for i, w in enumerate(weights))
    basis = np.concatenate((np.eye(n), 1j*np.eye(n)), axis=1)
    initial = _propagate(a, basis)
    target1 = weights[0] @ basis
    target2 = weights[1] @ target1
    second_independent = _propagate(b, basis)
    single_error = max(float(np.linalg.norm(initial-target1) / np.linalg.norm(target1)),
                       float(np.linalg.norm(second_independent-weights[1]@basis) /
                             np.linalg.norm(weights[1]@basis)))
    cascade_error = float(np.linalg.norm(_propagate(b, initial)-target2)/np.linalg.norm(target2))
    return dict(width=n, guide_visits=_depth(n), factor_programs=[a_fit,b_fit],
                compiler="Real bounded least squares, one deterministic start per matrix, 200 evaluations "
                         "maximum per fit, individual tap magnitudes <=2 in uncalibrated field units.",
                target_provenance="Same two independent row-normalized dense targets as architecture_screen.",
                single_stage_relative_error=single_error, cascade_relative_error=cascade_error,
                complex_field_pass=max(single_error,cascade_error) <= 1e-10,
                scope="Two specific fitted targets in the normalized weak-field operator. No universal "
                      "inverse-programming, semiconductor amplifier load or physical energy certificate.")


def _balanced_fwm_budget(width, visits, pitch_ghz):
    """Resize the archive's balanced, fixed-peak-power FWM example only."""
    packet_ps = 1000. / pitch_ghz
    pulse_scale = packet_ps / SLOT_PS
    circulating_pj = .008 * width
    native_pj = .0625 * width
    _, _, noise, (reference, weights, signal, extraction, _) = budget(
        width, visits, 1, 1, circulating_pj, native_pj, 0., reference_w=.075)
    reference *= pulse_scale
    weights *= pulse_scale
    wall_pj = (reference + weights + signal + extraction) / DC
    q = ETA*width/(2*width-1)
    return dict(model="Balanced factors only, archive partial electrical ledger",
                packet_ps=packet_ps, weight_pulse_ps=packet_ps, reference_pulse_ps=REFERENCE_PS*pulse_scale,
                native_input_pj=native_pj, nominal_native_output_pj=native_pj, circulating_pj=circulating_pj,
                nominal_net_gain_db=0., balanced_selected_power_fraction=q,
                nominal_restoration_db_per_visit=-10*log10(q),
                rail_energy_pj_before_dc=dict(reference=reference, programmed_weights=weights,
                                              signal_restoration=signal, extraction=extraction),
                conditional_partial_electrical_pj_per_vector=wall_pj,
                conditional_partial_fj_per_dense_mac=1000.*wall_pj/width**2,
                balanced_added_field_rms_before_extraction=noise)


def _check_width(width, seed, tooth_cap, pitch_ghz, span_thz):
    # The archive rounds the generic complex-product depth up to an even
    # number so the light returns to its initial band and conjugation parity.
    visits = _depth(width)
    (first, w1), (second, w2) = _planted_programs(width, seed)
    # Check a complete real and imaginary basis independently. Passing an
    # erroneous antilinear operator on just real inputs would hide a bad port.
    basis = np.concatenate((np.eye(width), 1j*np.eye(width)), axis=1)
    first_out = _propagate(first, basis)
    both_out = _propagate(second, first_out)
    expected_first = w1 @ basis
    expected_both = w2 @ expected_first
    first_error = float(np.linalg.norm(first_out-expected_first) / np.linalg.norm(expected_first))
    both_error = float(np.linalg.norm(both_out-expected_both) / np.linalg.norm(expected_both))
    teeth = 2*width-1
    span = (teeth-1)*pitch_ghz/1000.
    return dict(width=width, guide_visits=visits, pump_teeth=teeth, pump_span_thz=span,
                retained_teeth_per_visit=width, raw_first_order_idler_teeth=3*width-2,
                useful_dense_macs_per_guide_traversal=width**2/visits,
                selected_cross_terms_per_guide_traversal=width**2,
                conditional_balanced_fwm=_balanced_fwm_budget(width, visits, pitch_ghz),
                within_pump_budget=teeth <= tooth_cap and span <= span_thz+1e-12,
                single_stage_factor_product_relative_error=first_error,
                cascade_factor_product_relative_error=both_error,
                factor_product_complex_field_pass=max(first_error,both_error) <= 1e-10,
                target_provenance="factor-generated for the factor_product errors",
                independently_supplied_dense_matrices_tested=2 if width == 8 else 0,
                native_gain=assess_native_gain([], "repeated-hankel-product", width),
                passes_field_spectrum_and_gain=False)


def _archive_point():
    # Exact arguments of the archived 75 mW rebalanced FWM single-cell read.
    width, visits = 128, 66
    output_pj = 8. * 10**.1
    wall_pj, fj, noise, _ = budget(width, visits, 1, 1, 1.024, output_pj, 0., reference_w=.075)
    q = ETA*width/(2*width-1)
    return dict(width=width, guide_visits=visits, reused_nonlinear_guides=1,
                pump_teeth=255, pitch_ghz=50., pump_span_thz=12.7, packet_ps=20.,
                reference_mw=75., total_weight_mw=100./3., circulating_pj=1.024,
                input_pj=8., nominal_output_pj=output_pj, balanced_pass_transmission=q,
                nominal_restoration_db_per_visit=-10*log10(q),
                archived_partial_wall_pj_per_vector=float(wall_pj),
                archived_partial_fj_per_mac=float(fj),
                balanced_added_field_rms_before_extraction=float(noise),
                archived_raw_deterministic_field_rms_on_factor_product=.7421,
                archived_calibrated_deterministic_field_rms_on_factor_product=.4275,
                archived_fitted_field_multiplier=2.9825,
                excludes="Input encoding, unallocated bias, switching, trimming and cooling. "
                         "Program-dependent distortion and balanced-factor noise use separate tests.",
                source="archive/2026-11-25-mvm/notes/scattering_multipliers.md#reducing-the-energy-of-the-66-pass-cell")


def serial_baseline(widths, seed, tooth_cap, pitch_ghz, span_thz):
    if not widths or any(type(n) is not int or n < 2 for n in widths):
        raise ValueError("Use integer widths of at least two.")
    if type(seed) is not int or seed < 0 or type(tooth_cap) is not int or tooth_cap < 1:
        raise ValueError("Use a nonnegative seed and a positive integer tooth limit.")
    if not all(isfinite(v) and v > 0 for v in (pitch_ghz, span_thz)):
        raise ValueError("Pitch and span must be positive and finite.")
    return dict(experiment="repeated-hankel-product", status="serial-product control",
                architecture="One reusable conjugating guide, independent Hankel pump on every visit",
                target_provenance="Per-width tests use two independent 5%-perturbed archived factor "
                                  "programs. The separate width-eight test inverse-programs supplied dense matrices.",
                ideal_port="Alternating A/B data bands at equal pitch. Even depth returns to A. "
                           "The ideal field check grants common unity gain and ideal filtering on every visit.",
                reused_nonlinear_data_guides=1, signal_receivers_in_core=0,
                reference="A and B swap each visit. DFG uses the same programmed pump band in both "
                          "directions (f_h = f_A + f_B). FWM uses the same programmed pump band plus "
                          "one fixed optical reference (f_R + f_h = f_A + f_B). The factors are "
                          "independently programmed every visit. The tooth cap counts programmable "
                          "weight teeth; the FWM reference is one additional optical line.",
                balanced_fwm_assumptions=dict(source="archive/2026-11-25-mvm/notes/hankel_product_energy.py",
                    in_guide_reference_mw=75., in_guide_total_weight_mw=100./3.,
                    reference_source_efficiency=LASER, net_weight_delivery_efficiency=1/MEMORY_COST,
                    added_signal_efficiency=SOA, dc_efficiency=DC,
                    native_input_and_output_pj_per_tooth=.0625, circulating_pj_per_tooth=.008,
                    pulse_scaling="The 20 ps data and weight packets and 24 ps reference are scaled by "
                                  "the native packet duration divided by 20 ps, at fixed control-beam powers. "
                                  "Assumes unchanged weak transfer, ideal phase matching and ideal filtering. "
                                  "The external port returns to its input energy for a unitary target.",
                    normalization="These energy and noise numbers use equal-power weight teeth with a "
                                  "balanced unitary factor on every visit. At fixed total pump power a "
                                  "general target factor H(h) becomes sqrt(eta) H(h)/||h||_2, requiring "
                                  "factor-specific restoration. The supplied fits use uncalibrated taps.",
                    comparison="This FWM point uses a different pump power, source efficiency, pulse "
                               "normalization and packet energy from the stored circular SFG stress test. "
                               "It excludes input encoding, fixed bias, extra routing loss, switching, "
                               "trimming and cooling. Noise excludes extraction, pump noise and distortion. "
                               "Neither the fitted factors nor a loaded native interface are priced."),
                seed=seed, tooth_cap=tooth_cap, pump_pitch_ghz=pitch_ghz, pump_span_limit_thz=span_thz,
                widths=[_check_width(n,seed,tooth_cap,pitch_ghz,span_thz) for n in widths],
                supplied_dense_test=_matched_dense_test(seed) if 8 in widths else None,
                physical=dict(energy_fj_per_mac=None, optical_handoff_verified=False,
                              required_net_gain_db=0., meets_gain_budget_at_all_widths=False),
                passes_field_spectrum_and_gain=False, historical_fwm=_archive_point())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--widths", type=int, nargs="+", default=[8,24,48])
    parser.add_argument("--seed", type=int, default=271828)
    parser.add_argument("--tooth-cap", type=int, default=64)
    parser.add_argument("--pitch-ghz", type=float, default=25.)
    parser.add_argument("--span-thz", type=float, default=6.5)
    args = parser.parse_args()
    print(json.dumps(serial_baseline(args.widths,args.seed,args.tooth_cap,args.pitch_ghz,args.span_thz),
                     indent=2, allow_nan=False))
