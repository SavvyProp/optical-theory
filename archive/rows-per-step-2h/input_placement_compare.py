"""Compare amplifier placement on exactly the same challenging optical input sequence."""

from dataclasses import replace
import json
from pathlib import Path
import numpy as np

from input_active import DEN, FRONT, WEIGHT, NativePSA, native_spectra
from input_active_stream import active_wave_batch
from input_replay import evaluate
from input_stress import inputs

HERE = Path(__file__).resolve().parent


def run(m, burst, kind, seed):
    names, vectors = inputs(seed)
    front = NativePSA(
        replace(
            FRONT,
            nominal_gain_db=10.0,
            length_mm=0.875,
            feed_loading=1.15 * 9 * 128 / 132,
            cold_amplitude_scale=1.025,
            oversample=4,
        ),
        624001,
    )
    raw = front.spectrum_to_wave(native_spectra(vectors))
    raw += front.vacuum(raw.shape)
    ip = evaluate(m, "variable", burst=burst, slot_ps=167.5)
    settings = {
        "separate": dict(gain_db=2.0, length_mm=0.42),
        "shared_return": dict(shared_front=True, gain_db=3.0, length_mm=0.65, front_gain_offset_db=-3.0),
        "post_tap": dict(
            shared_front=True, placement="post_tap", length_mm=1.6, front_gain_offset_db=3.0
        ),
        "post_tap_long": dict(
            shared_front=True,
            placement="post_tap",
            length_mm=3.0,
            front_gain_offset_db=4.0,
            coupling=0.52,
        ),
    }[kind]
    if kind == "separate":
        words = np.concatenate([front.apply(w[None])[0] for w in raw])
        meter = front.meter()
    else:
        words = raw
        meter = None
    r = active_wave_batch(words, ip, seed=734880, front_gain_db=10.0, **settings)
    fs = front.fs
    fields = np.fft.fft(r["signals_by_slot"][..., fs : 2 * fs], axis=-1)[..., :132] / fs
    corrected = fields * r["weight_preemphasis"][:, None].conj()
    target = front.wave_to_spectrum(raw) * np.sqrt(10.0)
    err = np.sqrt(
        np.sum(abs(corrected - target[None]) ** 2, axis=(0, 2, 3))
        / (np.sum(abs(target) ** 2, axis=(1, 2)) * len(fields))
    )
    sub = {}
    for name in dict.fromkeys(names):
        ix = names == name
        sub[str(name)] = dict(
            vectors=int(ix.sum()),
            mean_rms=float(np.sqrt(np.mean(err[ix] ** 2))),
            worst_vector_rms=float(max(err[ix])),
        )
    inv = np.mean(10 ** (np.asarray(r["slot_input_excess_db"]) / 10))
    matrix = WEIGHT / DEN * inv
    pre = meter["supplied_fj_mac"] if meter else 0.0
    return dict(
        m=m,
        burst=burst,
        mode=kind,
        settings=settings,
        seed=seed,
        fs=fs,
        signal_vectors=len(vectors),
        matrix_pump_projection_fj_mac=matrix,
        input_RF_fj_mac=r["rf_fj_mac"],
        original_front_pump_fj_mac=pre,
        new_gain_pump_fj_mac=r["pump_fj_mac"],
        peak_all_front_or_replay_pump_w=max(
            r["peak_pump_w"], meter["actual_peak_w_per_guide"] if meter else 0.0
        ),
        isolated_matrix_plus_input_front_and_replay_fj_mac=matrix
        + pre
        + r["pump_fj_mac"]
        + r["rf_fj_mac"],
        input_active_guides=16 if kind == "separate" else 8,
        input_pump_ports=32 if kind == "separate" else 16,
        input_area_including_all_front_and_replay_mm2_dense=ip["area_mm2"]
        + r["area_extra_mm2"]["low"]
        + (8 * (1.45 + 2 * 0.0381 + (0.875 - 0.84) * 0.01) if kind == "separate" else 0.0),
        initial_latency_increment_ps=r["initial_input_latency_ps"],
        families=sub,
    )


if __name__ == "__main__":
    rows = []
    for m, b in ((64, 4), (32, 8)):
        for kind in ("separate", "shared_return", "post_tap"):
            rows.append(run(m, b, kind, 575115))
    rows.append(run(32, 4, "post_tap_long", 575115))
    (HERE / "input_placement_compare.json").write_text(
        json.dumps(
            dict(
                rows=rows,
                note="Exact same 40 normalized vectors and component noise seeds. Standalone front plus input distribution. Static weight calibration follows the implemented architecture, including its original nominal matrix front-gain reference. The matrix cost is a frozen inverse-exposure projection; full system records measure actual matrix pumps.",
            ),
            indent=1,
        )
        + "\n"
    )
