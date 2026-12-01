"""Optional active input buffer: one native parametric stage inside each of 8 loops.

Independent pump packets for each occupied lap live in the same external
6.7-ns reservoir per rail. A fixed packet returns for the same time slot on
the next vector, so irregular idle time costs no input-to-pump retiming.
The eight nonlinear guides are shared by the packets. This is an input
module sensitivity, with no claim of loaded end-to-end qualification.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import argparse
import json
import math
import sys

import numpy as np

from input_replay import (
    C,
    NG,
    T,
    RAILS,
    MACS,
    CARDS,
    _round_trip,
    _variable_tap,
    db_to_power,
    drive_wave,
    evaluate,
)

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "eight-rail-dot-1h/restoration"))
from amplifier import Pump, NativePSA, native_spectra

FRONT = Pump(
    nominal_gain_db=9.5,
    length_mm=0.84,
    coupling=0.54,
    return_db=1.7,
    guard_ps=2.0,
    feed_loading=1.13 * (10**0.95 - 1) * 128 / 132,
    terminal_pad=12.0,
    terminal_order=0,
    cold_amplitude_scale=1.04,
    oversample=2,
    slices=5,
    steps=4,
)
NATIVE_FRONT = 10**0.95
WEIGHT = 4.561802136771838
DEN = evaluate(128)["mean_inverse_input_power"]


def gain_program(k, eta, cfg):
    """One variable pump packet per active return on the shared physical guide."""
    nominal = cfg["gain_db"]
    if nominal is None:
        db = np.zeros(k - 1)
    else:
        coordinate = np.linspace(-1.0, 1.0, k - 1) if k > 2 else np.zeros(1)
        db = nominal * np.maximum(0.02, 1 + cfg.get("gain_slope", 0.0) * coordinate)
    increments = 10 ** (db / 10)
    prefix = np.r_[1.0, np.cumprod(eta * increments)]
    shares = prefix ** (cfg.get("exponent", 0.5) - 1.0)
    return db, increments, shares / np.cumsum(shares[::-1])[::-1]


def sample(cfg, *, calibration=3, validation=5, seed=88917, storage=None):
    m = cfg["m"]
    b = cfg["burst"]
    gain = cfg["gain_db"]
    length = cfg["length_mm"]
    spacing = cfg.get("slot_ps", 180.0)
    el = cfg.get("electrode_mm", 4.5)
    group = 1
    a = CARDS["low"]
    s = 1024 // m
    k = s // b
    if k < 2:
        raise ValueError("At least one return is required for this comparison")
    active = gain is not None
    if active and not 0 < length < b * spacing * C / NG - el - 1.5:
        raise ValueError("Active guide does not fit the available round trip")
    settings = dict(m=m, family="variable", slot_ps=spacing, burst=b, electrode_mm=el, rf_group=group)
    ref = evaluate(**settings)
    issue = ref["issue_ns"] * 1000
    path, loss = _round_trip(b, spacing, a, "variable", el)
    if active:
        loss -= length * a["passive_db_cm"] / 10
    eta = float(db_to_power(loss))
    gains_db, vector_gain, ideal = gain_program(k, eta, cfg)
    states = 2 * np.arccos(np.sqrt(ideal)) / np.pi
    states[0] = 2 * np.arcsin(np.sqrt(ideal[0])) / np.pi
    times = np.arange(k) * b * spacing
    bias = np.mean(states)
    front = NativePSA(FRONT, seed)
    fs = front.fs
    ns = front.ns
    offsets = (np.arange(ns) / fs - 1.5) * T
    angles, pj, volts = drive_wave(states, times, issue, el, group, 16.0, 10.0, bias, times, offsets)
    angles = angles[0] * np.pi / 2
    nominal_front = np.sqrt(db_to_power(a["switch_db"]))
    nominal_shares = [ideal[0]]
    held = 1 - ideal[0]
    cores = []
    for j in range(1, k):
        inc = held * eta
        g = vector_gain[j - 1]
        if active:
            feed = cfg.get("feed_scale", 1.0) * (g - 1) * 128 / 132 * NATIVE_FRONT * inc
            settings_amp = replace(
                FRONT,
                nominal_gain_db=gains_db[j - 1],
                length_mm=length,
                cold_amplitude_scale=cfg.get("cold_scale", 1.0),
                coupling=cfg.get("coupling", 0.54),
                feed_loading=feed,
                oversample=cfg.get("oversample", 2),
            )
            cores.append(NativePSA(settings_amp, seed + 131101 * j))
        nominal_shares.append(inc * g * ideal[j])
        held = inc * g * (1 - ideal[j])
    wave_omega = 2 * np.pi * (np.fft.fftfreq(ns, T / fs) - 65.5 / T)
    passive_length = path - (length if active else 0)
    transfer = np.exp(-0.5j * 1.0e-6 * 13.0 * passive_length * wave_omega**2)
    rng = np.random.default_rng(seed + 13)
    truth = []
    observed = []
    spills = []
    vacuum = lambda: front.vacuum((1, 8, ns))
    for frame in range(calibration + validation):
        coords = rng.standard_normal((1, 1024))
        x = front.spectrum_to_wave(native_spectra(coords))
        x, _ = front.apply(x + vacuum())
        truth.append(front.wave_to_spectrum(x)[0])
        # Complementary MZI ports see opposite signs of the same vacuum.
        v = vacuum()
        y = np.sin(angles[0]) * x + np.cos(angles[0]) * v
        held = np.cos(angles[0]) * x - np.sin(angles[0]) * v
        emitted = [nominal_front * y + np.sqrt(1 - nominal_front**2) * vacuum()]
        held = nominal_front * held + np.sqrt(1 - nominal_front**2) * vacuum()
        for j in range(1, k):
            held = np.fft.ifft(np.fft.fft(held) * transfer) * np.sqrt(eta) + np.sqrt(1 - eta) * vacuum()
            if active:
                held, _ = cores[j - 1].apply(held)
            v = vacuum()
            y = np.cos(angles[j]) * held + np.sin(angles[j]) * v
            held = np.sin(angles[j]) * held - np.cos(angles[j]) * v
            emitted.append(y)
        observed.append([front.wave_to_spectrum(y)[0] for y in emitted])
        spills.append(
            [1 - (np.linalg.norm(y[..., fs : 2 * fs]) / np.linalg.norm(y)) ** 2 for y in emitted]
        )
    truth = np.array(truth)
    obs = np.array(observed)
    # Compile a complex linear per-tooth response from independent matched
    # calibration words. Average over rails because all 8 guides follow the
    # same nominal transfer; nonlinear errors remain on independent holdouts.
    train = truth[:calibration, None, :, :]
    test = truth[calibration:, None, :, :]
    gains = (train.conj() * obs[:calibration]).sum(axis=(0, 2)) / (abs(train) ** 2).sum(axis=(0, 2))
    corrected = obs[calibration:] / gains[None, :, None, :]
    e = corrected - test
    slot_err = np.sqrt((abs(e) ** 2).sum(axis=(0, 2, 3)) / (abs(test) ** 2).sum())
    # Area/loss of final passive B-copy butterfly and spatial network already
    # present in ref. Replace its modeled ring efficiency with calibrated
    # active gain per slot and tooth, accounting for all matrix weights.
    old = ref["ring"]
    pass_hold = []
    held = 1.0
    for j, q in enumerate(old["extraction_fractions"]):
        if j:
            held *= db_to_power(old["lap_db"])
        pass_hold.append(held * q * nominal_front**2)
        held *= 1 - q
    ext = (
        10 ** (np.array(ref["slot_input_excess_db"]).reshape(k, b) / 10.0) * np.array(pass_hold)[:, None]
    )
    ratio = float(np.mean(ext[:, :, None] / abs(gains)[:, None, :] ** 2))
    rf = RAILS * pj * 1000 / MACS
    meters = [c.meter() for c in cores]
    pump = sum(row["supplied_fj_mac"] for row in meters)
    # The gain fits inside a paid loop track. Do not double charge the
    # displaced passive length; both pump landings and the full PSA cell
    # allocation include local access, filtering, and mode conversion.
    extra = 8 * (1.45 + 2 * 0.0381 - min(length, 0.84) * a["passive_pitch_mm"]) if active else 0.0
    result = dict(
        spec=cfg,
        calibration_vectors=calibration,
        holdout_vectors=validation,
        fs=fs,
        read_spacing_ns=ref["issue_ns"],
        absorbed_guide_loss_db=loss,
        matrix_input_multiplier=ratio,
        projected_matrix_fj_mac=WEIGHT * ratio / DEN,
        additional_pump_fj_mac=pump,
        rf_fj_mac=rf,
        replay_rf_and_matrix_and_active_pump_fj_mac=WEIGHT * ratio / DEN + pump + rf,
        input_area_mm2=ref["area_mm2"] + extra,
        nonlinear_guides_added=8 if active else 0,
        peak_additional_guide_pump_w=max((z["actual_peak_w_per_guide"] for z in meters), default=0.0),
        rms_extra_coordinate_error=float(np.sqrt(np.mean(slot_err**2))),
        worst_lap_rms=float(max(slot_err)),
        rms_by_lap=slot_err.tolist(),
        worst_guard_energy=float(np.max(spills)),
        amplifier_independent_pump_packets=8 * (k - 1) if active else 0,
        amplifier_independent_circulating_fiber_loops=8 if active else 0,
        additional_pump_connection_sites=16 if active else 0,
        rf_peak_v=volts,
    )
    if storage is not None:
        storage.append(result)
    return result


def main(full):
    path = HERE / "input_active.json"
    opts = []
    if full:
        for m, b in ((64, 2), (64, 4), (64, 8), (32, 2), (32, 4), (32, 8)):
            opts.append(dict(m=m, burst=b, gain_db=None, length_mm=0.0))
            for gain in (0.5, 1.0, 2.0, 3.0, 4.0):
                for length in (0.42, 0.7, 1.0, 1.5, 2.0, 3.0):
                    opts.append(dict(m=m, burst=b, gain_db=gain, length_mm=length))
    else:
        opts = [
            dict(m=32, burst=4, gain_db=g, length_mm=l)
            for g, l in ((None, 0.0), (0.5, 0.7), (1.0, 1.0), (2.0, 1.5))
        ]
    rows = []
    for opt in opts:
        sample(opt, storage=rows)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                dict(
                    rows=rows,
                    planned=len(opts),
                    note="Input subsystem only. Matrix fJ scaled with inverse calibrated mode power; other 901 terms excluded. Each of 8 PSAs has one circulating external reservoir with a distinct packet for each active return. High field, vacuum, guard and feed are propagated per vector. Passive B-copy and spatial sections common to candidate and control.",
                ),
                indent=1,
            )
            + "\n"
        )
        tmp.replace(path)
    print("active-buffer screens", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    main(p.parse_args().full)
