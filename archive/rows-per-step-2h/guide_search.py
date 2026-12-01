"""Time-limited optical weight-mask search for the 64- and 32-row schedules.

The objective here is matrix pump energy. Input distribution, frequency
restoration, gain and RF are evaluated in the system replays.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
import sqlite3
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "eight-rail-dot-1h"
sys.path.insert(0, str(REF))
from campaign import CARDS, DEFAULT, T, U, packet_response

FROZEN = json.loads((REF / "qualification/901-two-word-independent.json").read_text())
BASE = np.mean([stage["matrix_fj"] for stage in FROZEN["stages"]])
MATERIALS = ("reference_low_loss_fig2_gvd", "reference_moderate_loss_fig2_gvd")


@lru_cache(maxsize=96)
def reference(row):
    cfg = dict(DEFAULT, rows=1, bands=1, length=9., pump_pad=0.)
    a = packet_response(CARDS[MATERIALS[0]], cfg, row, 0, 0, nodes=10)[0]
    return np.linalg.inv(a)


def reservoir_scale(length, coupling, material):
    power_loss_db = 1.7 + material["high_db_cm"] * length / 10
    returned = coupling * 10 ** (-power_loss_db / 20)
    refill = (1 + 95 * (1 - returned)**2) / (96 * (1 - coupling**2))
    step_loss = .15 + material["native_idler_db_cm"] * length / 10
    early_fields = np.mean(10 ** (step_loss * np.arange(8) / 10))
    return refill * early_fields


def evaluate(rng, m, length, pad, coupling, material_name, anchor_last):
    reuse = 128 // m
    group = int(rng.integers(132 // reuse))
    anchor = reuse * group + (reuse - 1 if anchor_last else 0)
    row = reuse * group + int(rng.integers(reuse))
    card = CARDS[material_name]
    cfg = dict(DEFAULT, rows=1, bands=1, length=length, pump_pad=pad)
    a = packet_response(card, cfg, anchor, 0, 0, nodes=10)[0]
    # Two quadratures of a real dense row projection have covariance set by
    # its output encoder vector. Use identical targets for the 9 mm control.
    block = rng.normal(size=(128, 128)) / 32.
    target = U[row] @ block @ U.T
    pump = np.linalg.solve(a, target)
    base = reference(anchor) @ target
    ratio = np.vdot(pump, pump).real / np.vdot(base, base).real
    ratio *= reservoir_scale(length, coupling, card) / reservoir_scale(9., .71, CARDS[MATERIALS[0]])
    ratio *= (T + pad) / T
    # This manufacturing sensitivity changes one programmed guide's field,
    # not the truth used to program the matrix. It is a local diagnostic.
    phase = rng.normal(0, .02, len(pump))
    error = np.linalg.norm(a @ (pump * np.exp(1j * phase)) - target) / np.linalg.norm(target)
    return float(BASE * ratio), float(error), anchor


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(path)


def run(seconds, output=HERE):
    output.mkdir(parents=True,exist_ok=True)
    if not (output/"guide-trials.sqlite").exists() and (output/"guide-trials.sqlite.gz").exists():
        raise SystemExit("This directory already contains the completed compressed search. Select a new --out directory.")
    db = sqlite3.connect(output / "guide-trials.sqlite")
    db.execute("create table if not exists trials(m int, length real, pad real, coupling real, material text, last_anchor int, pump real, phase_error real, anchor int, at real)")
    db.execute("create table if not exists timer(active real, started real, finished real)")
    timer = db.execute("select * from timer").fetchone()
    active, started, _ = timer or (0., time.time(), None)
    if not timer:
        db.execute("insert into timer values(?,?,null)", (active, started))
        db.commit()
    index = db.execute("select count(*) from trials").fetchone()[0]
    rng = np.random.default_rng(820261130 + index)
    grid = np.arange(5., 15.125, .25)
    elites = defaultdict(list)
    next_save = time.monotonic()
    last_time = time.monotonic()
    while active < seconds:
        m = (64, 32)[index % 2]
        material = MATERIALS[int(rng.random() < .18)]
        old = elites[(m, material)]
        if old and rng.random() < .55:
            _, prev_length, prev_pad, prev_coupling = old[int(rng.integers(len(old)))]
            length = float(np.clip(prev_length + rng.choice([-.75, -.25, 0., .25, .75]), 5., 15.))
            pad = round(float(np.clip(prev_pad + rng.normal(0, .45), 0, 3)), 1)
            coupling = round(float(np.clip(prev_coupling + rng.normal(0, .02), .50, .90)), 2)
        else:
            length = float(rng.choice(grid))
            pad = round(float(rng.uniform(0, 3)), 1)
            coupling = round(float(rng.uniform(.50, .90)), 2)
        if index % 61 == 0:
            length, pad, coupling = 9., 0., .71
        last_anchor = int(rng.integers(2))
        pump, err, anchor = evaluate(rng, m, length, pad, coupling, material, last_anchor)
        now = time.monotonic()
        elapsed = now - last_time
        if elapsed < 12:
            active += elapsed
        last_time = now
        db.execute("insert into trials values (?,?,?,?,?,?,?,?,?,?)",
                   (m, length, pad, coupling, material, last_anchor, pump, err, anchor, time.time()))
        if np.isfinite(pump):
            key = (pump, length, pad, coupling)
            if all(v[1:] != key[1:] for v in old):
                old.append(key)
                old.sort()
                del old[12:]
        index += 1
        if now >= next_save or active >= seconds:
            finished = time.time() if active >= seconds else None
            db.execute("update timer set active=?,finished=?", (active, finished))
            db.commit()
            save(output / "guide-progress.json", dict(active_seconds=active, requested_seconds=seconds,
                 trials=index, started_utc=datetime.fromtimestamp(started, timezone.utc).isoformat(),
                 updated_utc=datetime.now(timezone.utc).isoformat(), complete=bool(finished)))
            next_save = now + 15
    db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=7200)
    parser.add_argument("--out",type=Path,default=HERE)
    args=parser.parse_args()
    run(args.seconds,args.out)
