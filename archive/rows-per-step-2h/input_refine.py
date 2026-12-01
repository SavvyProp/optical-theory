"""Refine the active return pump sequence and independently replay selected designs.

One local-search worker continuously proposes a broad draw or a mutation of
nondominated parents across two row schedules, several burst depths and
several precision/energy tradeoffs. Periodic fresh-seed checks use the fully
clock-synchronous signal and pump memory on the larger native optical grid.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

import numpy as np

from input_active import FRONT, NativePSA, native_spectra, sample, WEIGHT, DEN
from input_active_stream import active_wave_batch
from input_replay import evaluate

HERE = Path(__file__).resolve().parent
PARAMS = dict(
    gain_db=(0.15, 6.0),
    gain_slope=(-0.98, 0.98),
    length_mm=(0.18, 1.25),
    coupling=(0.32, 0.87),
    feed_scale=(0.45, 1.65),
    cold_scale=(0.87, 1.15),
    exponent=(0.0, 1.3),
)
CATS = [(m, b) for m in (64, 32) for b in (2, 4, 8) if 40 % b == 0]
FIELDS = (
    "projected_matrix_fj_mac",
    "additional_pump_fj_mac",
    "rf_fj_mac",
    "rms_extra_coordinate_error",
    "worst_lap_rms",
    "peak_additional_guide_pump_w",
    "input_area_mm2",
)


def draw(rng, old=None):
    spec = dict(m=64, burst=4, slot_ps=167.5, electrode_mm=rng.choice((4.5, 6.0, 9.0, 12.0)))
    for name, (lo, hi) in PARAMS.items():
        if old is None:
            p = rng.uniform(lo, hi)
        else:
            p = old[name]
            if rng.random() < 0.55:
                p += rng.gauss(0, 0.11 * (hi - lo))
        spec[name] = round(max(lo, min(hi, p)), 4)
    return spec


def score(r, alpha, noise):
    rms = r["rms_extra_coordinate_error"]
    return (
        alpha * r["projected_matrix_fj_mac"]
        + r["additional_pump_fj_mac"]
        + r["rf_fj_mac"]
        + 40 * max(0.0, rms - noise)
        + 0.08 * r["input_area_mm2"]
        + max(0.0, r["peak_additional_guide_pump_w"] - 12.0)
    )


def replay_limit(cfg, seed):
    p = NativePSA(replace(FRONT, oversample=4), seed + 123)
    x = p.spectrum_to_wave(native_spectra(np.random.default_rng(seed + 42).normal(size=(8, 1024))))
    signals = np.concatenate([p.apply(w[None] + p.vacuum((1, 8, p.ns)))[0] for w in x])
    spec = dict(cfg)
    ip = evaluate(
        spec.pop("m"),
        "variable",
        burst=spec.pop("burst"),
        slot_ps=spec.pop("slot_ps"),
        electrode_mm=spec.pop("electrode_mm"),
    )
    r = active_wave_batch(signals, ip, seed=seed, calibration_vectors=8, **spec)
    fs = p.fs
    y = np.fft.fft(r["signals_by_slot"][..., fs : 2 * fs], axis=-1)[..., :132] / fs
    corrected = y * r["weight_preemphasis"][:, None].conj()
    ref = p.wave_to_spectrum(signals)
    per = np.sqrt(np.sum(abs(corrected - ref[None]) ** 2, axis=(1, 2, 3)) / np.sum(abs(ref) ** 2))
    return dict(
        spec=cfg,
        seed=seed,
        calls=8,
        fs=fs,
        projected_matrix_fj_mac=WEIGHT / DEN * np.mean(10 ** (np.array(r["slot_input_excess_db"]) / 10)),
        additional_pump_fj_mac=r["pump_fj_mac"],
        rf_fj_mac=r["rf_fj_mac"],
        rms_extra_coordinate_error=np.sqrt(np.mean(per**2)),
        worst_lap_rms=float(max(per)),
        peak_additional_guide_pump_w=r["peak_pump_w"],
        input_area_mm2=ip["area_mm2"] + r["area_extra_mm2"]["low"],
    )


def main(seconds, seed):
    rng = random.Random(seed)
    start = time.monotonic()
    i = 0
    last = 0
    rows = defaultdict(list)
    checked = set()
    trials = HERE / "input_refinements.jsonl"
    holdouts = HERE / "input_active_holdouts.jsonl"
    progress = HERE / "input_active_progress.json"
    stamp = lambda: datetime.now(timezone.utc).isoformat()
    started = stamp()
    forms = [(0.5, 0.025), (0.5, 0.05), (1.0, 0.025), (1.0, 0.05), (1.0, 0.075)]
    while time.monotonic() - start < seconds:
        m, b = CATS[i % len(CATS)]
        subset = rows[m, b]
        old = None
        if subset and i > 60 and rng.random() < 0.72:
            alpha, noise = rng.choice(forms)
            parents = sorted(subset, key=lambda r: score(r, alpha, noise))[: min(12, len(subset))]
            old = rng.choice(parents)["spec"]
        cfg = draw(rng, old)
        cfg.update(m=m, burst=b)
        r = sample(cfg, calibration=3, validation=4, seed=98937)
        rec = {k: r[k] for k in FIELDS}
        rec["spec"] = cfg
        rows[m, b].append(rec)
        with trials.open("a") as f:
            f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        i += 1
        if i == 60 or i % 96 == 0:
            for _ in range(4):
                m, b = rng.choice(CATS)
                alpha, noise = rng.choice(forms)
                y = sorted(rows[m, b], key=lambda r: score(r, alpha, noise))
                z = next((q["spec"] for q in y if tuple(q["spec"].values()) not in checked), None)
                if z is None:
                    continue
                checked.add(tuple(z.values()))
                fr = replay_limit(z, 176493 + i)
                with holdouts.open("a") as f:
                    f.write(json.dumps(fr, separators=(",", ":")) + "\n")
        elapsed = time.monotonic() - start
        if elapsed - last > 15 or elapsed >= seconds:
            best = {}
            for (m, b), cases in rows.items():
                best[f"m{m}-b{b}"] = {
                    f"{alpha}-{noise}": min(cases, key=lambda r: score(r, alpha, noise))
                    for alpha, noise in forms
                }
            tmp = progress.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(
                    dict(
                        started_utc=started,
                        updated_utc=stamp(),
                        active_seconds=elapsed,
                        requested_seconds=seconds,
                        completed=elapsed >= seconds,
                        trials=i,
                        holdouts=len(checked),
                        best=best,
                        seed=seed,
                    ),
                    indent=1,
                )
                + "\n"
            )
            tmp.replace(progress)
            last = elapsed
    print(i, "candidate circuits and", len(checked), "independent active-buffer replays")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=float, default=3600.0)
    p.add_argument("--seed", type=int, default=341592)
    opts = p.parse_args()
    main(opts.seconds, opts.seed)
