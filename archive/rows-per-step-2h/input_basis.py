"""Worst real input direction of the time distribution, checked on all 128 axes."""

from pathlib import Path
import json
from functools import lru_cache
import numpy as np
from input_validation import native_words, propagate_network
from input_replay import T, evaluate
from input_validation import PORT

HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=8)
def _full_weight_correction(key, fs, chip_beta2, fiber_beta2, group, compensation_fraction, summary):
    settings = json.loads(key)
    t = (np.arange(3 * fs) / fs - 1.5) * T
    omega2 = (2 * np.pi * (np.fft.fftfreq(3 * fs, T / fs) - 65.5 / T)) ** 2
    # Exact standalone native optical reference plane. No recorded upstream
    # amplifier, tested vector, weight matrix, or nonlinear output enters this
    # calibration. Guard regions on this reference basis are exactly zero.
    basis = np.zeros((128, 3 * fs), complex)
    basis[:, fs : 2 * fs] = np.fft.ifft(PORT.T, n=fs, axis=-1) * fs
    fields = propagate_network(settings, t, basis, omega2, chip_beta2, fiber_beta2, which=group)
    correction = []
    condition = []
    weight = []
    worst_weight = []
    residual = []
    for wave, amp, _ in fields:
        N = (np.fft.fft(wave[:, fs : 2 * fs], axis=-1)[:, :132] / (fs * amp)).T
        u, s, vh = np.linalg.svd(N, full_matrices=False)
        if s[-1] < 0.02:
            raise ValueError("Input basis inverse is poorly conditioned for this geometry.")
        inv = (vh.conj().T / s) @ u.conj().T
        q = PORT.conj() @ inv.conj()
        if compensation_fraction != 1:
            q = compensation_fraction * q + (1 - compensation_fraction) * np.eye(132)
        correction.append(q)
        condition.append(float(s[0] / s[-1]))
        weight.append(float(np.mean(s**-2)))
        worst_weight.append(float(s[-1] ** -2))
        residual.append(float(np.linalg.norm(q @ N.conj() - PORT.conj(), ord=2)))
    if summary:
        return dict(
            rail_group=group,
            calibration_inputs=128,
            condition_max=max(condition),
            max_slot_mean_weight_norm_squared_ratio=max(weight),
            worst_arbitrary_row_weight_norm_squared_ratio=max(worst_weight),
            postfit_operator_residual=max(residual),
        )
    return np.asarray(correction)


def full_weight_correction(
    settings,
    fs,
    *,
    chip_beta2=-13.0,
    fiber_beta2=-21.7,
    group=0,
    compensation_fraction=1.0,
    summary=False
):
    """Map (slot,132,132): the old complex DFG row right-multiplies Q.

    For source RF group g, Q = conjugate(C @ pinv(N)) where C is the
    immutable 132-by-128 native encoder and N is its 128 independent
    postfront basis vectors sent through the exact same 3T input network.
    The caller supplies the physical fields from dispersive_input with no
    additional per-tooth correction. Calibration is independent of inference
    vectors/upstream errors. Column-specific constant propagation loss is
    handled independently by the source fields and their matrix coefficients.
    """
    return _full_weight_correction(
        json.dumps(settings, sort_keys=True),
        int(fs),
        float(chip_beta2),
        float(fiber_beta2),
        int(group),
        float(compensation_fraction),
        summary,
    )


def record(settings, *, fs=512, gvd=-13.0, fiber=-21.7):
    t, f, center, modes, native, words = native_words(73031, "basis", fs)
    omega2 = (2 * np.pi * np.fft.fftfreq(len(t), T / fs)) ** 2
    fields = propagate_network(settings, t, words, omega2, gvd, fiber)
    rms = []
    worst = []
    power = []
    fidelity = []
    cond = []
    weights = []
    worst_weights = []
    for wave, amplitude, beta in fields:
        wave = wave / amplitude
        demod = wave[:, center] @ modes.conj().T / fs
        compensated = demod * np.exp(-0.5j * 1.0e-6 * beta * (2 * np.pi * f) ** 2)
        field = compensated - native
        real = np.concatenate([field.real, field.imag], axis=1)
        singular = np.linalg.svd(real, compute_uv=False)
        rms.append(np.sqrt(np.mean(singular**2)))
        worst.append(singular[0])
        # Arbitrary complex pump coefficients suffice to precondition the full
        # complex-linear column code. Singular values on these 128 columns
        # are unchanged if the external real coordinates are unitarily rotated.
        u, v, vh = np.linalg.svd(demod.T, full_matrices=False)
        corr = (vh.conj().T / v) @ u.conj().T
        weights.append(np.mean(v**-2))
        worst_weights.append(v[-1] ** -2)
        cond.append(v[0] / v[-1])
        fidelity.append(np.linalg.norm(corr @ demod.T - np.eye(128), ord=2))
        outside = np.concatenate([wave[:, : center[0]], wave[:, center[-1] + 1 :]], axis=1) / np.sqrt(fs)
        # Compute the real spectral norm using the smaller time-domain Gram matrix.
        power.append(max(0.0, float(np.linalg.eigvalsh((outside @ outside.conj().T).real)[-1])))
    return dict(
        spec=settings,
        fs=fs,
        input_basis=128,
        chip_beta2_ps2_km=gvd,
        worst_slot_real_operator_error=max(worst),
        mean_basis_mode_rms_after_phase=np.sqrt(np.mean(np.square(rms))),
        worst_outside_word_energy_fraction_for_any_unit_real_input=max(power),
        full_static_inverse_condition_max=max(cond),
        full_static_inverse_max_slot_mean_row_weight_norm_scale_sq=max(weights),
        full_static_inverse_worst_arbitrary_row_weight_norm_scale_sq=max(worst_weights),
        full_static_inverse_residual_operator_norm=max(fidelity),
    )


def main():
    rows = []
    for m in (64, 32):
        for spec in (
            dict(family="tree"),
            dict(family="variable", burst=4),
            dict(family="fiber_arms", fiber_levels=1, fiber_interface_db=0.75),
        ):
            rows.append(record(dict(m=m, **spec)))
    (HERE / "input_basis.json").write_text(
        json.dumps(
            dict(
                note="Complete isolated native 128-real-coordinate basis per identical rail. Singular-value table reports worst input orientation after stable per-tooth phase recompilation. Full arbitrary per-row weight refit checked separately; it needs calibrated stable finite-word responses.",
                rows=rows,
            ),
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
