"""Check native input/replay operating range, isolated from the matrix waveguides."""

from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from input_active import FRONT, NativePSA, native_spectra
from input_active_stream import active_wave_batch
from input_replay import T, evaluate
from input_validation import PORT

HERE = Path(__file__).resolve().parent


def inputs(seed):
    rng = np.random.default_rng(seed)
    vectors = []
    names = []
    for frame in range(5):
        for family in (
            "gaussian",
            "binary",
            "gaussian",
            "64-coordinates",
            "one-coordinate-per-rail",
            "gaussian",
            "time-focus",
            "gaussian-after-focus",
        ):
            x = np.zeros((8, 128), float)
            if family.startswith("gaussian"):
                x = rng.normal(size=x.shape)
            elif family == "binary":
                x = rng.choice([-1, 1.0], size=x.shape)
            elif family == "64-coordinates":
                ids = rng.choice(1024, 64, replace=False)
                x.ravel()[ids] = rng.normal(size=len(ids))
            elif family == "one-coordinate-per-rail":
                x[np.arange(8), rng.integers(128, size=8)] = rng.choice([-1.0, 1.0], size=8)
            else:
                # The top real coordinate singular vector produces maximum
                # electric amplitude at a particular time within the native word.
                t = rng.uniform(0.1, 0.9, size=8)
                f = np.arange(132) / T
                for rail in range(8):
                    coeff = np.exp(2j * np.pi * f * t[rail] * T) @ PORT
                    _, _, vh = np.linalg.svd(np.stack([coeff.real, coeff.imag]), full_matrices=False)
                    x[rail] = vh[0]
            x *= 32.0 / np.linalg.norm(x)
            names.append(family)
            vectors.append(x.ravel())
    return np.array(names), np.array(vectors)


def check(m, burst, shared):
    names, vectors = inputs(575115)
    p = NativePSA(
        replace(
            FRONT,
            nominal_gain_db=10.0,
            length_mm=0.875,
            cold_amplitude_scale=1.025,
            feed_loading=1.15 * 9 * 128 / 132,
            oversample=4,
        ),
        604199,
    )
    raw = p.spectrum_to_wave(native_spectra(vectors))
    raw += p.vacuum(raw.shape)
    if shared:
        source = raw
    else:
        source = np.concatenate([p.apply(t[None])[0] for t in raw])
    ip = evaluate(m, "variable", burst=burst, slot_ps=167.5)
    costs = (
        dict(gain_db=3.0, length_mm=0.65, front_gain_offset_db=-3.0)
        if shared
        else dict(gain_db=2.0, length_mm=0.42)
    )
    live = active_wave_batch(source, ip, shared_front=shared, seed=781901, front_gain_db=10.0, **costs)
    out = np.fft.fft(live["signals_by_slot"][..., p.fs : 2 * p.fs], axis=-1)[..., :132] / p.fs
    measured = out * live["weight_preemphasis"][:, None].conj()
    truth = p.wave_to_spectrum(raw) * np.sqrt(10.0)
    previous = p.wave_to_spectrum(source) * (np.sqrt(10.0) if shared else 1.0)
    # Per-input RMS over every row step, rail and encoded carrier.
    calc = lambda ref: np.sqrt(
        np.sum(abs(measured - ref[None]) ** 2, axis=(0, 2, 3))
        / (np.sum(abs(ref) ** 2, axis=(1, 2)) * len(measured))
    )
    err = calc(truth)
    extra = calc(previous)
    data = {}
    for key in dict.fromkeys(names):
        select = names == key
        crest = abs(raw[select, :, p.fs : 2 * p.fs]) ** 2
        data[str(key)] = dict(
            vectors=int(np.sum(select)),
            normalized_logical_energy=1024,
            input_peak_to_mean_temporal_power=float(np.max(crest) / np.mean(crest)),
            mean_error_vs_nominal_raw=float(np.sqrt(np.mean(err[select] ** 2))),
            mean_incremental_vs_postfront=float(np.sqrt(np.mean(extra[select] ** 2))),
        )
    return dict(
        m=m,
        burst=burst,
        shared_front=shared,
        source_photons_per_coordinate=500000,
        cross_frame_sequence=names.tolist(),
        families=data,
        shape_vs_raw_isolated_front_and_buffer=True,
    )


if __name__ == "__main__":
    results = [check(m, b, share) for m, b in ((64, 4), (32, 8)) for share in (False, True)]
    (HERE / "input_stress.json").write_text(json.dumps(results, indent=1) + "\n")
