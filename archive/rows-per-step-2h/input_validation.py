"""Finite-band and cross-frame checks for the native input replay network."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from input_replay import C, NG, T, CARDS, db_to_power, drive_wave, evaluate, ring_program

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eight-rail-long-guides"))
from rows import native_encoder

PORT = native_encoder()
F, D = PORT.shape


def native_words(seed, components, fs):
    """A finite 41.67-ps input word and sufficient zero padding for propagation."""
    rng = np.random.default_rng(seed)
    if components == "basis":
        coords = np.eye(D)
    else:
        coords = rng.normal(size=(int(components), D))
    t = (np.arange(6 * fs) / fs - 3) * T
    center = np.arange(5 * fs // 2, 7 * fs // 2)
    u = t[center] / T + 0.5
    f = (np.arange(F) - (F - 1) / 2) / T
    modes = np.exp(2j * np.pi * f[:, None] * T * u)
    native = coords @ PORT.T
    words = np.zeros((len(coords), len(t)), complex)
    words[:, center] = native @ modes
    return t, f, center, modes, native, words


def phy_plan(settings):
    plan = evaluate(**settings)
    return dict(
        family=plan["family"],
        B=plan["burst"],
        S=plan["slots"],
        spacing=plan["slot_ps"],
        issue_ps=plan["issue_ns"] * 1000,
        a=CARDS[plan["allocation"]],
        el=plan["electrode_mm"],
        group=plan["rf_group"],
        tap=settings.get("tap"),
        exponent=settings.get("exponent", 0.5),
        edge=settings.get("edge_ps", 16.0),
        margin=settings.get("margin_ps", 10.0),
        bias=settings.get("phase_bias"),
        n_fiber=plan["fiber_arm_levels"],
    )


def propagate(waves, beta_length, omega2):
    if abs(beta_length) < 1e-16:
        return waves
    return np.fft.ifft(
        np.fft.fft(waves, axis=-1) * np.exp(0.5j * 1.0e-6 * beta_length * omega2), axis=-1
    )


def propagate_network(
    settings,
    t,
    words,
    omega2,
    chip_gvd,
    fiber_gvd,
    slot_count=None,
    phase_bias_rad=0.0,
    amplitude_error=0.0,
    which=0,
    extinction_db=None,
):
    """Impulse response to a single vector, with periodic RF only. Return every
    main tap and its passive burst path, including later echoes on request.
    """
    p = phy_plan(settings)
    S, B = p["S"], p["B"]
    K = S // B
    count = K if slot_count is None else slot_count // B
    if p["family"] in ("tree", "fiber_tree", "fiber_arms"):
        emitted = [words]
        ref = [1.0]
        route_length = [0.0]
    else:
        states, times, bias, qideal, loop, eta, lap_db = ring_program(
            p["family"],
            B,
            S,
            p["spacing"],
            p["issue_ps"],
            p["a"],
            p["el"],
            p["tap"],
            p["exponent"],
            p["edge"],
            p["margin"],
            p["bias"],
        )
        centers = np.arange(count) * B * p["spacing"]
        angles = (
            drive_wave(
                states,
                times,
                p["issue_ps"],
                p["el"],
                p["group"],
                p["edge"],
                p["margin"],
                bias,
                centers,
                sample_offsets=t,
            )[0][which]
            * np.pi
            / 2
        )
        angles = (angles - bias * np.pi / 2) * (1 + amplitude_error) + bias * np.pi / 2 + phase_bias_rad
        # A fixed lossless coupler preceding an ideal, two-port MZI gives a
        # finite complex extinction ratio in both bar and cross states. Both
        # columns below follow from the same unitary at every timestamp.
        leak = 0.0 if extinction_db is None else 10 ** (-extinction_db / 20)
        main = np.sqrt(1 - leak**2)
        sn, cs = np.sin(angles), np.cos(angles)
        u00 = main * sn + 1j * leak * cs
        u10 = main * cs - 1j * leak * sn
        u01 = main * cs + 1j * leak * sn
        u11 = -main * sn + 1j * leak * cs
        # Scalar electrical phase mismatch and calibrated passive phase are
        # distinct. The latter is included in the carrier-drift sensitivity.
        emitted = []
        ref = []
        route_length = []
        fac = np.sqrt(eta)
        if p["family"] == "fixed":
            q = qideal[0]
            held = words * u00[0]
            for j in range(count):
                if j:
                    held = propagate(held, chip_gvd * loop, omega2) * fac * u01[j]
                emitted.append(np.sqrt(q) * held)
                ref.append(float(np.sqrt(q) * (np.sqrt((1 - q) * eta) ** j)))
                route_length.append(j * loop)
                held = held * np.sqrt(1 - q)
        else:
            held = words * u10[0]
            emitted.append(words * u00[0])
            ref.append(np.sqrt(qideal[0]))
            route_length.append(0.0)
            ideal_held = np.sqrt(1 - qideal[0])
            for j in range(1, count):
                held = propagate(held, chip_gvd * loop, omega2) * fac
                emitted.append(held * u01[j])
                ref.append((np.sqrt(qideal[j]) * ideal_held * fac if j < K else 1.0))
                route_length.append(j * loop)
                if j < K:
                    ideal_held *= np.sqrt((1 - qideal[j]) * eta)
                held = held * u11[j]
    out = []
    stage_count = B.bit_length() - 1
    for j, (source, ideal, length) in enumerate(zip(emitted, ref, route_length)):
        for b in range(B):
            chip = fiber = 0.0
            for stage in range(stage_count):
                if b >> stage & 1:
                    if p["family"] == "fiber_tree" or (
                        p["family"] == "fiber_arms" and stage >= stage_count - p["n_fiber"]
                    ):
                        fiber += (2**stage) * p["spacing"] * C / 1.468
                    else:
                        chip += (2**stage) * p["spacing"] * C / NG
            wave = propagate(source, chip * chip_gvd + fiber * fiber_gvd, omega2)
            # Deterministic sign of ring and complementary splitter is calibrated
            # per programmed packet. Only one complementary spatial port is
            # needed for its amplitude (the second has equal magnitude).
            sign = (-1) ** max(0, j - 1) if p["family"] == "variable" else 1
            out.append((sign * wave, ideal, (length + chip) * chip_gvd + fiber * fiber_gvd))
    return out


def finite_test(
    settings,
    chip_gvd,
    fiber_gvd,
    fs=256,
    components=12,
    seed=13101,
    phase_bias_rad=0.0,
    amplitude_error=0.0,
):
    t, f, center, modes, native, words = native_words(seed, components, fs)
    omega2 = (2 * np.pi * np.fft.fftfreq(len(t), T / fs)) ** 2
    fields = propagate_network(
        settings,
        t,
        words,
        omega2,
        chip_gvd,
        fiber_gvd,
        phase_bias_rad=phase_bias_rad,
        amplitude_error=amplitude_error,
    )
    ref2 = np.linalg.norm(native) ** 2
    before = []
    after = []
    spill = []
    scalars = []
    for wave, amplitude, beta_length in fields:
        wave = wave / max(amplitude, 1e-30)
        received = wave[:, center] @ modes.conj().T / fs
        phase = np.exp(-0.5j * 1.0e-6 * beta_length * (2 * np.pi * f) ** 2)
        before.append(np.linalg.norm(received - native) ** 2 / ref2)
        after.append(np.linalg.norm(received * phase - native) ** 2 / ref2)
        spill.append(max(0.0, 1 - (np.linalg.norm(wave[:, center]) / np.linalg.norm(wave)) ** 2))
        scalars.append(abs(np.vdot(native, received * phase)) / ref2)
    return dict(
        input_coordinate_rms_uncomp=float(np.sqrt(np.mean(before))),
        input_coordinate_rms_after_known_tooth_phase=float(np.sqrt(np.mean(after))),
        worst_slot_input_rms_after_known_tooth_phase=float(np.sqrt(max(after))),
        worst_outside_word_energy=float(max(spill)),
        calibrated_mean_field_gain_range=[min(scalars), max(scalars)],
        chip_beta2_ps2_km=chip_gvd,
        fiber_beta2_ps2_km=fiber_gvd,
        static_angle_bias_rad=phase_bias_rad,
        rf_amplitude_error=amplitude_error,
        tested_words=components,
        fs=fs,
    )


def frame_leakage(
    settings,
    fs=192,
    seed=67331,
    old_frames=4,
    extinction_db=None,
    phase_bias_rad=0.0,
    amplitude_error=0.0,
):
    """Coherently combine every lingering tap from a different preceding vector.
    Test exact frame offset; no integer ratio between loop lap and issue assumed.
    """
    p = phy_plan(settings)
    if p["family"] not in ("fixed", "variable"):
        return dict(
            previous_vector_rms=0.0,
            previous_vector_max_rms=0.0,
            previous_vector_dark_reference="isolated rectangular words",
        )
    t, f, ctr, modes, native, w = native_words(seed, 4, fs)
    omega2 = (2 * np.pi * np.fft.fftfreq(len(t), T / fs)) ** 2
    needed = (
        int(
            np.ceil(
                (old_frames * p["issue_ps"] + p["S"] * p["spacing"] + 4 * T) / (p["B"] * p["spacing"])
            )
        )
        * p["B"]
    )
    imperfections = dict(
        extinction_db=extinction_db, phase_bias_rad=phase_bias_rad, amplitude_error=amplitude_error
    )
    old = propagate_network(settings, t, w, omega2, -13.0, -21.7, slot_count=needed, **imperfections)
    current = old[: p["S"]]
    # Interpolate arbitrary relative arrival offset including complex tone
    # rotation. Global phase is unknown; sum field magnitudes across any
    # overlapping replicas to give the worst coherent addition.
    measure = []
    for l, (wave, _, _) in enumerate(current):
        total = np.zeros_like(abs(wave[:, ctr]))
        for frame in range(1, old_frames + 1):
            want = frame * p["issue_ps"] + l * p["spacing"]
            for j in range(
                max(0, int((want - 3 * T) // p["spacing"])),
                min(len(old), int((want + 3 * T) // p["spacing"]) + 1),
            ):
                offset = want - j * p["spacing"]
                if abs(offset) > 3 * T:
                    continue
                pos = (t[ctr] + offset - t[0]) * fs / T
                i = np.floor(pos).astype(int)
                frac = pos - i
                ok = (i >= 0) & (i + 1 < len(t))
                stale = old[j][0]
                total[:, ok] += np.abs(stale[:, i[ok]] * (1 - frac[ok]) + stale[:, i[ok] + 1] * frac[ok])
        measure.append(float(np.linalg.norm(total) / np.linalg.norm(wave[:, ctr])))
    return dict(
        previous_vector_rms=float(np.sqrt(np.mean(np.square(measure)))),
        previous_vector_max_rms=max(measure),
        traced_old_slots=len(old),
        old_calls_with_worst_relative_phase=old_frames,
        switch_extinction_db=extinction_db,
        static_angle_bias_rad=phase_bias_rad,
        rf_amplitude_error=amplitude_error,
        tested_words=4,
    )


def jitter_sensitivity(settings, sigma_phase=0.01, envelope_fs=2.0):
    """Quasistatic error common to every use of a physical arm within a vector.
    Carrier jitter is independently locked; envelope jitter is measured at fixed carrier phase.
    """
    p = phy_plan(settings)
    B = p["B"]
    S = p["S"]
    K = S // B
    visits = np.arange(S) // B
    bits = np.array([int(k).bit_count() for k in np.arange(S) % B])
    independent_variances = bits + visits**2
    f = (np.arange(132) - 65.5) * 0.024
    phase_variance = (sigma_phase**2 + (2 * np.pi * f * envelope_fs * 1e-3) ** 2)[
        None, :
    ] * independent_variances[:, None]
    err = np.sqrt(np.mean(2 * (1 - np.exp(-phase_variance / 2))))
    return dict(
        incremental_expected_field_rms=float(err),
        residual_carrier_phase_per_physical_delay_rad=sigma_phase,
        residual_envelope_timing_per_physical_delay_fs=envelope_fs,
        max_quasistatic_laps=int(K - 1),
        standalone_replay_error_only=True,
    )


def main(sample_size):
    plans = []
    for m in (64, 32):
        plans.extend(
            [
                dict(m=m, family="tree"),
                dict(m=m, family="variable", burst=1),
                dict(m=m, family="variable", burst=4),
                dict(m=m, family="variable", burst=8),
                dict(m=m, family="fixed", burst=4),
                dict(m=m, family="fiber_arms", fiber_levels=1, fiber_interface_db=0.75),
            ]
        )
    rows = []
    for plan in plans:
        rows.append(
            dict(
                spec=plan,
                nominal=finite_test(plan, -13.0, -21.7, components=sample_size),
                dispersion_stress=finite_test(plan, -100.0, -21.7, components=sample_size),
                switch_stress=finite_test(
                    plan,
                    -13.0,
                    -21.7,
                    components=sample_size,
                    amplitude_error=0.01,
                    phase_bias_rad=0.005,
                ),
                phase_and_delay_stress=jitter_sensitivity(plan),
                previous_frame=frame_leakage(plan),
                imperfect_extinction=frame_leakage(
                    plan, extinction_db=30, phase_bias_rad=0.005, amplitude_error=0.01
                ),
                imperfect_extinction_aligned=frame_leakage(
                    dict(plan, issue_ns=1024 / plan["m"] * 0.18),
                    extinction_db=30,
                    phase_bias_rad=0.005,
                    amplitude_error=0.01,
                ),
            )
        )
    example = dict(
        fiber_beta2_label="Assumed standard telecom fiber value; actual PM/packaged fiber must be characterized.",
        chip_beta2_label="-13 ps^2/km is the archived projected DFG ridge; passive delay cross-section must be independently characterized.",
        estimator="Projection of each centered 41.67 ps input word onto its 132 optical carriers before the column guides. The per-tooth phase alternative assumes stable discrete phase response precompensated in each weight packet. This is a separate input-module sensitivity.",
        rows=rows,
    )
    (HERE / "input_validation.json").write_text(json.dumps(example, indent=1) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--words", type=int, default=16)
    opts = parser.parse_args()
    main(opts.words)
