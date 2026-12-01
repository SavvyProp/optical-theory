"""Cold/hot, time-step convergence and correlated phase errors for long post-tap amplifiers."""

from dataclasses import replace
from pathlib import Path
import json

import numpy as np
from input_active import FRONT, DEN, WEIGHT, NativePSA, native_spectra
from input_active_stream import active_wave_batch
from input_replay import evaluate

HERE = Path(__file__).resolve().parent


def compare(b):
    length, offset = (6.0, 6.0) if b == 1 else (4.5, 5.0)
    p = NativePSA(replace(FRONT, oversample=4), 975142)
    raw = p.spectrum_to_wave(native_spectra(np.random.default_rng(556019).normal(size=(4, 1024))))
    raw += p.vacuum(raw.shape)
    ref = p.wave_to_spectrum(raw) * np.sqrt(10.0)
    spec = dict(
        placement="post_tap",
        shared_front=True,
        length_mm=length,
        front_gain_offset_db=offset,
        output_gain_slope_db=2.5,
        pump_guard_ps=3.0,
        coupling=0.63,
        exponent=1.0,
    )
    ip = evaluate(32, "variable", burst=b, slot_ps=167.5, electrode_mm=6.0)

    def calc(**extra):
        r = active_wave_batch(
            raw, ip, front_gain_db=10.0, seed=152154, calibration_vectors=5, **spec, **extra
        )
        amp = np.fft.fft(r["signals_by_slot"][..., p.fs : 2 * p.fs], axis=-1)[..., :132] / p.fs
        amp *= r["weight_preemphasis"][:, None].conj()
        matrix = WEIGHT / DEN * np.mean(10 ** (np.array(r["slot_input_excess_db"]) / 10))
        cost = matrix + r["pump_fj_mac"] + r["rf_fj_mac"]
        return amp, dict(
            matrix_screen_fj_mac=matrix,
            pump_fj_mac=r["pump_fj_mac"],
            rf_fj_mac=r["rf_fj_mac"],
            input_and_matrix_screen_fj_mac=cost,
            peak_all_input_guides_w=r["peak_pump_w"],
            input_plus_front_dense_mm2=ip["area_mm2"] + r["area_extra_mm2"]["low"],
            rms=np.sqrt(np.sum(abs(amp - ref[None]) ** 2) / (len(amp) * np.sum(abs(ref) ** 2))),
        )

    old, probe = calc()
    base, high = calc(slices=10, steps=6)
    # Different slice counts use a different number of vacuum draws. Report
    # full holdout metrics separately; matched solver settings isolate drift.
    pdf = []
    for seed in (9195, 9196, 9197, 9198):
        noise, z = calc(
            slices=10,
            steps=6,
            carrier_phase_drift_rad=0.006,
            envelope_delay_error_fs=1.0,
            drift_seed=seed,
        )
        diff = np.sqrt(np.sum(abs(noise - base) ** 2, axis=(1, 2, 3)) / np.sum(abs(ref) ** 2))
        pdf.append(dict(incremental_rms=np.sqrt(np.mean(diff**2)), worst_slot=max(diff)))
    return dict(
        m=32,
        burst=b,
        spec=spec,
        fs=p.fs,
        nominal_5x4=probe,
        refined_10x6=high,
        drift=0.006,
        envelope_fs=1.0,
        drift_draws=pdf,
    )


if __name__ == "__main__":
    rows = []
    for b in (2, 1):
        rows.append(compare(b))
        target = HERE / "input_long_check.json"
        target.write_text(json.dumps(rows, indent=1) + "\n")
