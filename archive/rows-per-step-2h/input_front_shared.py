"""Test an eight-guide input amplifier reused at later times for optical replay.

The MZI first loads raw x into its data loop. On its first return a strong
resident pump supplies its native front gain. Subsequent returns see weaker
resident pumps in exactly the same 8 physical guides. All pump slots use the
same length, coupling, return path and vector period.
"""

from __future__ import annotations
import argparse
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import random
import numpy as np

from input_active import FRONT, DEN, WEIGHT, NativePSA, native_spectra
from input_active_stream import active_wave_batch
from input_replay import evaluate

HERE = Path(__file__).resolve().parent


def test(m, burst, pump, seed, *, nc=5, nt=6, os=2):
    p = NativePSA(replace(FRONT, oversample=os), seed)
    rng = np.random.default_rng(seed + 497)
    raw = p.spectrum_to_wave(native_spectra(rng.normal(size=(nc, 1024))))
    raw += p.vacuum(raw.shape)
    ip = evaluate(m, "variable", burst=burst, slot_ps=167.5, electrode_mm=pump.get("electrode_mm", 4.5))
    r = active_wave_batch(
        raw,
        ip,
        shared_front=True,
        seed=seed + 937,
        front_gain_db=10.0,
        calibration_vectors=nt,
        **{k: v for k, v in pump.items() if k != "electrode_mm"},
    )
    fields = np.fft.fft(r["signals_by_slot"][..., p.fs : 2 * p.fs], axis=-1)[..., :132] / p.fs
    corrected = fields * r["weight_preemphasis"][:, None].conj()
    ref = p.wave_to_spectrum(raw) * 10**0.5
    rm = np.sqrt(np.sum(abs(corrected - ref[None]) ** 2, axis=(1, 2, 3)) / np.sum(abs(ref) ** 2))
    inv = np.mean(10 ** (np.asarray(r["slot_input_excess_db"]) / 10))
    matrix = WEIGHT / DEN * inv
    return dict(
        m=m,
        burst=burst,
        spec=pump,
        seed=seed,
        fs=p.fs,
        vectors=nc,
        calibrated_on=nt,
        rms_vs_raw_after_nominal_gain=float(np.sqrt(np.mean(rm**2))),
        worst_slot_rms=float(np.max(rm)),
        matrix_projection_fj_mac=matrix,
        all_input_gain_pumps_fj_mac=r["pump_fj_mac"],
        switch_rf_fj_mac=r["rf_fj_mac"],
        energy_score=matrix + r["pump_fj_mac"] + r["rf_fj_mac"],
        mirror_score=0.5 * matrix + r["pump_fj_mac"] + r["rf_fj_mac"],
        peak_w_per_guide=r["peak_pump_w"],
        latency_increment_ns=r["initial_input_latency_ps"] / 1000,
        separate_input_preamps=0,
        active_guides=8,
        pump_landings=16,
        eight_rail_pump_loops=8,
        first_pump_fj_mac=r["pump_meter_by_lap"][0]["supplied_fj_mac"],
    )


def main(draws):
    rows = []
    rng = random.Random(739836)
    trials = {}
    for m, b in ((64, 4), (32, 8)):
        settings = [
            dict(length_mm=length, gain_db=g)
            for length, g in (
                (0.68, 1.5),
                (0.84, 1.0),
                (0.68, 2.0),
                (0.84, 2.0),
                (0.58, 1.5),
                (0.58, 2.0),
                (0.73, 0.5),
                (0.73, 1.0),
            )
        ]
        for _ in range(draws):
            settings.append(
                dict(
                    gain_db=round(rng.uniform(0.15, 3.0), 3),
                    length_mm=round(rng.uniform(0.42, 1.1), 3),
                    gain_slope=round(rng.uniform(-0.85, 0.85), 3),
                    coupling=round(rng.uniform(0.43, 0.78), 3),
                    feed_scale=round(rng.uniform(0.7, 1.3), 3),
                    front_feed_scale=round(rng.uniform(0.85, 1.45), 3),
                    front_cold_scale=round(rng.uniform(0.92, 1.10), 3),
                    exponent=round(rng.uniform(0.0, 1.0), 3),
                    electrode_mm=rng.choice((4.5, 6.0, 9.0)),
                )
            )
        trials[m, b] = settings
    path = HERE / "input_front_shared.json"
    summary = {}
    for j in range(draws + 8):
        for (m, b), settings in trials.items():
            rows.append(test(m, b, settings[j], 381791))
        if j % 8 == 0 or j == draws + 7:
            for m, b in trials:
                sel = [r for r in rows if r["m"] == m]
                for err in (0.075, 0.10, 0.125):
                    yy = [
                        r
                        for r in sel
                        if r["rms_vs_raw_after_nominal_gain"] < err and r["peak_w_per_guide"] < 14.0
                    ]
                    if yy:
                        summary[f"m{m}-full-{err}"] = min(yy, key=lambda r: r["energy_score"])
                        summary[f"m{m}-mirror-{err}"] = min(yy, key=lambda r: r["mirror_score"])
            tmp = path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(complete=j == draws + 7, trials=len(rows), summary=summary, rows=rows), indent=1
                )
                + "\n"
            )
            tmp.replace(path)
    print(len(rows), "shared preamplifier and return circuits")


def offset_grid():
    rng = random.Random(71601)
    cases = [
        dict(gain_db=gain, front_gain_offset_db=offset, length_mm=length)
        for offset, gain, length in product(
            (-7.0, -5.0, -3.0, -1.0), (1.0, 2.0, 3.0), (0.46, 0.65, 0.84)
        )
    ]
    rng.shuffle(cases)
    records = []
    path = HERE / "input_shared_gain_control.json"
    for spec in cases:
        for m, b in ((64, 4), (32, 8)):
            records.append(test(m, b, spec, 37681, nc=4, nt=5))
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(records, indent=1) + "\n")
        temporary.replace(path)


def post_tap_grid():
    basic = [(1.3, 3), (1.6, 3), (1.0, 3), (1.3, 0), (1.6, 0), (1.6, 5), (2.0, 5)]
    cases = [dict(placement="post_tap", length_mm=l, front_gain_offset_db=q) for l, q in basic]
    grid = [
        dict(placement="post_tap", length_mm=l, front_gain_offset_db=q, coupling=c)
        for l, q, c in product((1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0), (0.0, 2.0, 4.0, 6.0), (0.52, 0.69))
    ]
    random.Random(905311).shuffle(grid)
    records = []
    path = HERE / "input_post_tap.json"
    for spec in cases + grid:
        for m, b in ((64, 4), (32, 8), (32, 4)):
            records.append(test(m, b, spec, 593353, nc=4, nt=5))
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(records, indent=1) + "\n")
        temporary.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--draws", type=int, default=160)
    p.add_argument("--offset-grid", action="store_true")
    p.add_argument("--post-tap", action="store_true")
    opts = p.parse_args()
    if opts.offset_grid:
        offset_grid()
    elif opts.post_tap:
        post_tap_grid()
    else:
        main(opts.draws)
