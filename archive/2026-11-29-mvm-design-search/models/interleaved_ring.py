"""Four real SFG rows per transit on a 50 GHz data grid, with four laps of eight guides."""

import argparse
from dataclasses import replace
from math import ceil, sqrt

import numpy as np
from scipy.optimize import brentq

from multirow_energy import Tile, budget, observe, operands, project, verify_encoding
from sfg_system import Design, N


class RealRowTile(Tile):
    """One interleaved set of signed pump coefficients for each output."""
    @property
    def inputs(self):
        return self.rows * np.arange(self.cols)

    @property
    def outputs(self):
        return self.inputs[-1] + np.arange(self.rows)


TILE = RealRowTile(4, N, N, 12.5)
STATIONS = 8
VISITS = np.arange(TILE.visits)
LAPS = VISITS // STATIONS
BASE = replace(Design(), read_rms=.08, slope_ratio=3.,
               weight_efficiency=.25 * 10**(-.2 / 10),
               input_transmission=.85 * 10**(-.2 / 10))
SWITCH_PJ = 2.


def powers(d, return_db):
    # A return crosses the input switch and delay once per completed lap.
    return 10**(-(VISITS*d.hop_db + LAPS*return_db) / 10)


def electrical(d, return_db):
    b = budget(TILE, d, isolated=True, visit_transmission=powers(d, return_db))
    return b, b.total + SWITCH_PJ*1000/N**2


def check_schedule():
    # Absolute time in 250 ps slots. A 3.25 ns loop is one slot modulo a frame.
    # Stations have fixed flight-time offsets; checking at the input suffices.
    period, flight = 4, 13
    occupied = set()
    for frame in range(32):
        for lap in range(TILE.visits // STATIONS):
            arrival = period*frame + flight*lap
            assert arrival not in occupied
            occupied.add(arrival)
    assert set((flight*np.unique(LAPS)) % period) == set(range(period))
    verify_encoding(TILE)
    # Uniform station spacing around the ring, one output packet per ns.
    # Each early row gets enough slots for the frames awaiting the last row.
    hold_slots = TILE.rows * sum(max(1, ceil(j * flight / (period * STATIONS)))
                                for j in range(TILE.visits))
    print(f"four laps, {STATIONS} stations, {hold_slots} dedicated row sample slots")


def simulate(d, loss, matrices):
    b, _ = electrical(d, loss)
    transmission = powers(d, loss)
    rng = np.random.default_rng(93218)

    def propagate(w, x, samples=2048, steps=20):
        return project(TILE, d, b, w, x, samples, steps, visit_transmission=transmission)

    # Four fixed scalar gains to correct mean attenuation with successive laps.
    # Learn once on separate programs, never refit a test matrix or vector.
    step = STATIONS * TILE.rows
    numerator, denominator = np.zeros(N // step), np.zeros(N // step)
    for _ in range(2):
        w, x = operands(rng, 8)
        raw = propagate(w, x).real.reshape(len(x), -1, step)
        ideal = (x @ w.T).reshape(raw.shape)
        numerator += np.sum(raw*ideal, axis=(0, 2))
        denominator += np.sum(raw**2, axis=(0, 2))
    gain = np.repeat(numerator / denominator, step)
    print("per-lap gains", np.round(gain[::step], 4))

    results = []
    for i in range(matrices):
        w, x = operands(rng, 8)
        z = propagate(w, x)
        truth = x @ w.T
        if i == 0:
            fine = propagate(w, x[:1], 4096, 40)
            refinement = np.linalg.norm(fine - z[:1]) / np.linalg.norm(truth[:1])
            assert refinement < .001, refinement
            print(f"grid refinement {refinement:.3%}")
        charge = observe(z, d, b, rng, 0.)
        writer = rng.normal(0, d.output_field_error, charge.shape)
        def error(g):
            emitted = np.clip(g*charge + writer, -d.clip, d.clip)
            return np.sum((emitted - truth)**2) / len(charge)
        results.append([error(1.), error(gain), np.sum(truth**2)])
    nominal, calibrated, target = np.transpose(results)
    per_matrix = np.sqrt(calibrated / target)
    print(f"{matrices} held-out matrices, RMS nominal {sqrt(sum(nominal)/sum(target)):.2%},"
          f" fixed gains {sqrt(sum(calibrated)/sum(target)):.2%},"
          f" matrix range {min(per_matrix):.2%} to {max(per_matrix):.2%}")
    repeated = np.full((N, N), 1/sqrt(N))
    aligned, null = gain * propagate(repeated, np.stack([np.ones(N), (-1.)**np.arange(N)]),
                                     samples=4096, steps=80).real
    print(f"aligned mean after clip {np.clip(aligned, -d.clip, d.clip).mean():.3f}"
          f" for target {sqrt(N):.3f}; signed null, noiseless RMS {sqrt(np.mean(null**2)):.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--propagate", action="store_true")
    parser.add_argument("--matrices", type=int, default=6)
    parser.add_argument("--slope", type=float, default=BASE.slope_ratio)
    args = parser.parse_args()
    if args.matrices <= 0 or args.slope <= 0:
        parser.error("A positive matrix count and conversion slope are required.")
    check_schedule()
    d = replace(BASE, slope_ratio=args.slope)
    for loss in (0., .2, .6, 1.):
        threshold = brentq(lambda k: electrical(replace(d, slope_ratio=k), loss)[1] - 10, .03, 100)
        print(f"extra return {loss:.2f} dB, energy-only threshold {threshold:.3f}x")
        for slope in (.25, 1., args.slope):
            b, total = electrical(replace(d, slope_ratio=slope), loss)
            print(f"  {slope:g}x: {total:.3f} fJ/MAC, {total*N**2/1000:.2f} pJ/vector")
    b, total = electrical(d, .2)
    print(f"rails: pump {b.pump:.3f}, output {b.regen:.3f}, LO {b.lo:.3f},"
          f" receiver+driver+ctrl {b.electronic:.3f}, input+driver {b.initial:.3f},"
          f" switching {SWITCH_PJ*1000/N**2:.3f}; port {b.port_photons:.0f} photons/unit")
    if electrical(d, 0)[1] < 10 < electrical(d, 10)[1]:
        limit = brentq(lambda db: electrical(d, db)[1] - 10, 0., 10)
        print(f"largest extra return loss at 10 fJ/MAC: {limit:.3f} dB")
    if args.propagate:
        simulate(d, .2, args.matrices)


if __name__ == "__main__":
    main()
