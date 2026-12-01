"""Independent residual carrier/timing drift in each physical arm and active return.

The same Gaussian rail phase error is reapplied on every traversal of its
physical loop. Nominal mask calibration remains unchanged. Identical noisy
native vectors and reservoir seeds isolate the additional field error.
"""

import json
from pathlib import Path
from dataclasses import replace
import numpy as np
from input_active import FRONT, NativePSA, native_spectra
from input_active_stream import active_wave_batch
from input_replay import evaluate

HERE = Path(__file__).resolve().parent


def check(m, burst, seeds=15):
    ip = evaluate(m, "variable", burst=burst, slot_ps=167.5)
    native = NativePSA(replace(FRONT, oversample=4), 58621)
    signals = np.concatenate(
        [
            native.apply(x[None] + native.vacuum((1, 8, native.ns)))[0]
            for x in native.spectrum_to_wave(
                native_spectra(np.random.default_rng(711025).normal(size=(4, 1024)))
            )
        ]
    )
    cfg = dict(gain_db=2.0, length_mm=0.42, seed=82131, calibration_vectors=6)

    def record(**extra):
        r = active_wave_batch(signals, ip, **cfg, **extra)
        sl = slice(native.fs, 2 * native.fs)
        out = np.fft.fft(r["signals_by_slot"][..., sl], axis=-1)[..., :132] / native.fs
        return out * r["weight_preemphasis"][:, None].conj()

    target = record()
    ref = native.wave_to_spectrum(signals)
    baseline = float(
        np.sqrt(np.sum(abs(target - ref[None]) ** 2) / (np.sum(abs(ref) ** 2) * len(target)))
    )
    byseed = []
    for seed in range(seeds):
        test = record(
            carrier_phase_drift_rad=0.006, envelope_delay_error_fs=1.0, drift_seed=seed + 99174
        )
        byseed.append(
            np.sqrt(np.sum(abs(test - target) ** 2, axis=(1, 2, 3)) / np.sum(abs(ref) ** 2)).tolist()
        )
    values = np.asarray(byseed)
    return dict(
        m=m,
        burst=burst,
        nominal_standalone_rms=baseline,
        physical_arm_phase_rms_rad=0.006,
        physical_arm_envelope_rms_fs=1.0,
        seeds=seeds,
        signal_vectors=len(signals),
        mean_incremental_rms=float(np.sqrt(np.mean(values**2))),
        median_seed_incremental_rms=float(np.median(np.sqrt(np.mean(values**2, axis=1)))),
        worst_seed_worst_slot_incremental_rms=float(np.max(values)),
        seed_rms=np.sqrt(np.mean(values**2, axis=1)).tolist(),
    )


if __name__ == "__main__":
    rows = [check(64, 4), check(32, 8)]
    (HERE / "input_tolerance.json").write_text(
        json.dumps(
            dict(
                scope="Isolated native replay; quasi-static errors after calibration accumulate on each repeated return. Nonlinear PSA and pump histories propagated. No electronics or pilot power credit.",
                rows=rows,
            ),
            indent=1,
        )
        + "\n"
    )
