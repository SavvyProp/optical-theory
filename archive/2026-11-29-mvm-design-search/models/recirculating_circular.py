"""Full-field cyclic SFG with a circulating data comb and accumulating raw idlers.

program() returns pre-emphasized, unscaled pump coefficients for one Fourier
period per slot. transfer() returns the calibrated weak-field arithmetic.
operating_point() prices delivered two-period pump pulses and the symmetric
optical fold, and leaves unknown device gains, noise and total energy open.
"""
from math import ceil, floor, log10, sqrt

import numpy as np


# One guide section, one return switch, and the extra idler hop allocation.
# models/search_hankel.py:mask_schedule also charges route-specific delay loss
# and optional pilot taps; the optimistic budgets below omit those.
DATA_HOP_DB = .2 + .2
IDLER_HOP_DB = DATA_HOP_DB + .1
SLOPE_PER_PJ = .008  # matched single-mode reference; loaded extrapolation
PUMP_WALL_EFFICIENCY = .25
PUMP_PERIODS = 2  # whole periods cover the accumulated relative delay
TEST_AMP_DB = 20.


def _inverses(n):
    step = np.arange(n)
    try:
        with np.errstate(over="raise"):
            return 10.**((DATA_HOP_DB*step + IDLER_HOP_DB*(n-1-step))/10.)
    except FloatingPointError as err:
        raise ValueError("Optical loss pre-emphasis exceeds the numerical power range.") from err


def program(weights):
    """Choose the lowest delivered pump energy among all cyclic start indices."""
    weights = np.asarray(weights)
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1] or len(weights) < 2:
        raise ValueError("Expected a full square matrix of width at least two.")
    n = len(weights)
    k = np.arange(n)
    diagonals = weights[(k[:, None]+k) % n, k]
    ramps = np.exp((2j*np.pi/n)*np.outer(k, k))
    pumps = np.fft.ifft(diagonals, axis=1).T * ramps
    energy = np.sum(abs(pumps)**2, axis=1)
    inverse = _inverses(n)
    # The stored idler always sees the same delay increment; only the start
    # and the final registered phase ramp depend on the chronological order.
    start = int(np.argmin([energy[(k+t) % n] @ inverse for t in k]))
    return pumps[(k+start) % n]*np.sqrt(inverse[:, None]), start


def transfer(weights):
    """Propagate every basis field through the first-order spectral recurrence.

    Each SFG step is linear convolution on physical bins 0..2N-2. Only the
    final extraction folds the upper band coherently onto the lower one.
    """
    pumps, start = program(weights)
    n = pumps.shape[1]
    raw_bins = np.arange(2*n-1)
    addresses = raw_bins[:, None] - np.arange(n)
    valid = (addresses >= 0) & (addresses < n)
    addresses = np.clip(addresses, 0, n-1)
    phase = np.exp(2j*np.pi*raw_bins/n)
    idler_hop = 10.**(-IDLER_HOP_DB/20.) * phase
    data_hop = 10.**(-DATA_HOP_DB/20.)
    idler = np.zeros((2*n-1, n), complex)
    data_amplitude = 1.
    for step, pump in enumerate(pumps):
        if step:
            idler *= idler_hop[:, None]
            data_amplitude *= data_hop
        idler += data_amplitude * valid * pump[addresses]
    idler *= (phase**(1-start))[:, None]
    folded = idler[:n].copy()
    folded[:-1] += idler[n:]
    # External T packet is split to make two internal guarded periods. This
    # input split and the output's symmetric fold each give 1/sqrt(2) field;
    # both are applied in the absolute-gain ledger below.
    return folded


def operating_point(n, pitch_ghz=25.):
    """Conditional worst-unit-row load at 1 Gvector/s; never a physical certificate."""
    if type(n) is not int or n < 2 or not np.isfinite(pitch_ghz) or pitch_ghz <= 0:
        raise ValueError("Use an integer native width of at least two and positive finite GHz.")
    # Parseval: sum_{m,s}|p_m[s]|^2 = ||W||_F^2/N = 1 for unit row norms.
    # The best cyclic start costs at most the mean over all starts, which is
    # mean(inverse). A matrix whose unit rows all read column zero has equal
    # energy in every mask, attaining the bound in this compiler.
    weighted_norm = float(np.mean(_inverses(n)))
    pump_ceiling_pj = .010 * n**2 * PUMP_WALL_EFFICIENCY
    # Choosing two full repeated periods makes guard energy exactly twice
    # the useful-period integral even when a programmed comb has a high crest.
    denominator = 2*2*PUMP_PERIODS*weighted_norm  # data split, fold, pump guard
    cases = {}
    photon_fj = 6.62607015e-34*299792458/1.54e-6*1e15
    for multiplier in (1, 4):
        slope = multiplier*SLOPE_PER_PJ
        preamp = slope*pump_ceiling_pj/denominator
        amp = 10.**(TEST_AMP_DB/10.)
        # At unity connector field gain, a/G is the electrical pump rail,
        # G is power gain. Under a quantum-limited phase-insensitive amplifier,
        # sigma^2 >= (G-1)/(2m), m = native photons/unit, real quadrature.
        # The coherent output energy increment alone is >= (1-1/G)Nm hν.
        a = 1000.*denominator/(slope*PUMP_WALL_EFFICIENCY*n**2)
        bounds = {}
        for efficiency in (1., .121):
            b = photon_fj/(2*.10**2*n*efficiency)
            optimal_g = sqrt((a+b)/b)
            bounds[str(efficiency)] = dict(
                optimal_amp_db=10.*log10(optimal_g),
                pump_and_added_coherent_light_lower_fj_mac=2*b*(optimal_g-1),
            )
        cases[str(multiplier)] = dict(
            loaded_slope_assumed_per_pj=slope,
            optimistic_preamp_gain_db_at_pump_ceiling=10.*log10(preamp),
            minimum_amp_gain_db_at_pump_ceiling=max(0., -10.*log10(preamp)),
            available_minus_required_db=10.*log10(preamp)+TEST_AMP_DB,
            required_pump_only_fj_mac_with_test_amp=a/amp,
            variable_amp_noise_energy_lower_bounds=bounds,
        )
    slot_ps = 1000./pitch_ghz*PUMP_PERIODS + 160.
    serial_frame_ps = n*max(slot_ps,320.)
    return dict(
        width=n, data_hop_db=DATA_HOP_DB, idler_hop_db=IDLER_HOP_DB,
        worst_loss_weighted_pump_norm=weighted_norm, charged_pump_periods=PUMP_PERIODS,
        data_guard_split_power=.5, fold_output_power=.5,
        native_packet_ps=1000./pitch_ghz, internal_pump_ps=1000.*PUMP_PERIODS/pitch_ghz,
        raw_upper_to_lower_shift_ghz=n*pitch_ghz,
        normalization_power_loss_db=10.*log10(denominator),
        full_10fj_allowance_spent_on_shaped_pump_pj=pump_ceiling_pj,
        test_amplifier_db=TEST_AMP_DB, slope_sensitivity=cases,
        guide_visits=n, macs_per_visit=n, pump_teeth=n, raw_idler_teeth=2*n-1,
        data_receivers=0, guides_per_serial_core=1, final_amplifiers_per_core=1,
        min_installed_guides_at_1gvec_s_visit_occupancy=ceil(n*slot_ps/1000.),
        single_core_rate_ceiling_gvec_s=1000./serial_frame_ps,
        min_serial_core_replicas_at_1gvec_s=ceil(serial_frame_ps/1000.),
        sources=[
            "design/hankel-accumulation.md (0.008/pJ and 25% pump efficiency)",
            "models/search_hankel.py:mask_schedule (section, return and idler losses, scheduling)",
            "models/coherent_system.py:Design (20 dB conditional amplifier, 1540 nm)",
            "models/search_native_dfg.py:evaluate (12.1% conditional amplifier wall efficiency)",
        ],
        scope=[
            "Power and energy bound the worst unit-row target of this compiler, including the "
            "one-column program with flat mask energies. They assume weak simultaneous SFG at "
            "the archived slope per useful Fourier period at the actual packet duration, "
            "flat spectral response and ideal ingress, carrier translation and output routing.",
            "An external T-long packet is split in two, one copy delayed by T and phase-registered "
            "through a time mux to make 2T at half the field power per useful period. After "
            "a final T-long extraction and spectral reversal-free N-bin wrap, the unused partner "
            "of the last bin is vacuum at the same 50:50 fold. Native field is restored with a single "
            "phase-insensitive amplifier. Mode filters, a differential delay, a fold translator, "
            "final phase ramp, extraction/translation and phase locks remain to be engineered.",
            "Throughput bounds charge a 160 ps guard for switching, at least two pump periods "
            "per visit, and a 320 ps single-guide flight-and-return floor. A full schedule can "
            "require additional guides, delay and switch loss.",
            "The optimistic pump ceiling leaves no budget for input light, controls, gain, "
            "additional routing, gain trimming, translation or noise. The variable-G bound prices "
            "pump and the amplifier's added coherent light only, granting a quantum-limited "
            "amp, unit-RMS outputs and 10% signed-field noise. Duty, saturation, real amplifier "
            "noise, and nonlinear backconversion/depletion require separate checks.",
        ],
        energy_fj_per_mac=None, loaded_native_gain_verified=False,
    )


def width_sweep(tooth_cap, pitch_ghz, span_thz):
    """Search all integer widths admitted by the pump source and span.

    The common span ceiling here is an explicit receiver/mixer sensitivity
    check in addition to the ordinary pump-source cap. Fixed-amp values are
    pump-only. Variable-amp results include a lower bound on added coherent
    light at ten percent signed-field RMS for a worst-case unit-row program.
    """
    if type(tooth_cap) is not int or tooth_cap < 1 or not all(
        np.isfinite(v) and v > 0 for v in (pitch_ghz, span_thz)
    ):
        raise ValueError("Use a positive integer tooth cap, positive finite pitch and span.")
    steps = floor((span_thz + 1e-12) * 1000 / pitch_ghz)
    pump_width = min(tooth_cap, 1 + steps)
    # Pump spans N-1 intervals; the 2N-1 raw idlers span 2(N-1).
    max_width = min(pump_width, 1 + steps // 2)
    best = {key: {"fixed_20db_pump_only": None, "variable_amp_1.0": None,
                  "variable_amp_0.121": None} for key in ("1", "4")}
    best_both = {key: dict(metrics) for key, metrics in best.items()}
    for n in range(2, pump_width + 1):
        costs = operating_point(n, pitch_ghz)["slope_sensitivity"]
        pump_span = (n-1)*pitch_ghz/1000
        for key, case in costs.items():
            floors = {"fixed_20db_pump_only": case["required_pump_only_fj_mac_with_test_amp"]}
            for efficiency, result in case["variable_amp_noise_energy_lower_bounds"].items():
                floors["variable_amp_" + efficiency] = result["pump_and_added_coherent_light_lower_fj_mac"]
            for name, value in floors.items():
                point = dict(width=n, lower_fj_mac=value, pump_span_thz=pump_span,
                             raw_idler_span_thz=2*pump_span)
                for frontier in ((best, best_both) if n <= max_width else (best,)):
                    old = frontier[key][name]
                    if old is None or value < old["lower_fj_mac"]:
                        frontier[key][name] = point
    both = dict(eligible_count=max(0, max_width-1), max_width=max_width if max_width >= 2 else None,
                best_by_slope=best_both)
    return dict(tooth_cap=tooth_cap, pitch_ghz=pitch_ghz, pump_span_limit_thz=span_thz,
                eligible_count=max(0, pump_width-1), min_width=2 if pump_width >= 2 else None,
                max_width=pump_width if pump_width >= 2 else None, best_by_slope=best,
                same_span_limit_on_raw_idlers=both)
