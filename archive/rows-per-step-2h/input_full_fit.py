"""Fit stable cross-tooth distortion of a nonlinear input path on independent native probes."""

from dataclasses import replace
from pathlib import Path
import json
import numpy as np
from input_active import FRONT, NativePSA, native_spectra
from input_active_stream import active_wave_batch
from input_replay import evaluate
from input_stress import inputs
from input_validation import PORT

HERE = Path(__file__).resolve().parent


def compare(b, l, offset, coupling):
    names, x = inputs(723418)
    maker = NativePSA(replace(FRONT, oversample=4), 813323)
    raw = maker.spectrum_to_wave(native_spectra(x))
    raw += maker.vacuum(raw.shape)
    ip = evaluate(32, "variable", burst=b, slot_ps=167.5)
    if b == 2:
        extra = dict(pump_guard_ps=3.0, output_gain_slope_db=2.5, exponent=1.0)
    else:
        extra = {}
    probe = active_wave_batch(
        raw,
        ip,
        shared_front=True,
        placement="post_tap",
        length_mm=l,
        front_gain_db=10.0,
        front_gain_offset_db=offset,
        coupling=coupling,
        calibration_vectors=48,
        full_fit_ridge=0.04,
        seed=385515,
        **extra
    )
    fs = maker.fs
    spectrum = np.fft.fft(probe["signals_by_slot"][..., fs : 2 * fs])[..., :132] / fs
    diag = probe["weight_preemphasis"][:, 0]
    nominal = spectrum * diag[:, None, None, :].conj()
    M = probe["extra_weight_matrix_before_phase"]
    corrected = np.einsum("svrf,sgf->svrg", nominal, M.conj(), optimize=True)
    target = maker.wave_to_spectrum(raw)[None] * np.sqrt(10.0)
    err = lambda y: np.sqrt(
        np.sum(abs(y - target) ** 2, axis=(0, 2, 3))
        / (np.sum(abs(target) ** 2, axis=(0, 2, 3)) * len(y))
    )
    before, after = err(nominal), err(corrected)
    # For isotropic target real row coefficients, the expected mask energy
    # is the squared Frobenius norm of its native encoding times the physical
    # static preconditioner. This compares the added full correction against
    # the existing diagonal, including the four unused native directions.
    pre0 = PORT.T[None, :, :] * diag[:, None, :]
    pre1 = (PORT.T[None, :, :] @ M) * diag[:, None, :]
    weight = float(np.sum(abs(pre1) ** 2) / np.sum(abs(pre0) ** 2))
    report = {}
    for name in dict.fromkeys(names):
        keep = names == name
        report[str(name)] = [
            float(np.sqrt(np.mean(before[keep] ** 2))),
            float(np.sqrt(np.mean(after[keep] ** 2))),
        ]
    return dict(
        m=32,
        burst=b,
        guide_mm=l,
        nominal_posttap_gain_db=10.0 + offset,
        coupling=coupling,
        calibration_vectors=48,
        holdout_vectors=len(x),
        matrix_pump_norm_ratio=weight,
        seed=385515,
        rms_before_after=report,
    )


if __name__ == "__main__":
    r = []
    for b, l, offset, c in ((8, 1.6, 3.0, 0.54), (4, 3.0, 4.0, 0.52), (2, 4.5, 5.0, 0.63)):
        r.append(compare(b, l, offset, c))
        (HERE / "input_full_fit.json").write_text(json.dumps(r, indent=1) + "\n")
