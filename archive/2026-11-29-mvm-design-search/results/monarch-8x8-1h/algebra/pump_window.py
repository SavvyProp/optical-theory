"""Normalize per-visit pump windows for optical phase ramps built with delays.

This model propagates single-vector finite rail windows. The pump is gated to
the nominal output slot. A blank optical guard isolates shifted neighboring
rail pulses. Wall power and insertion loss for the common envelope control are
not included. Holding zero outside the slot reproduces a finite pump pulse.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from fourier_rails import compile_rail
from native_guards import packet_envelope, target_matrix, norm_error


def visit_window(shape, periods, ns, shift, reg, limit):
    g = packet_envelope(periods, ns, shape)
    t = (np.arange(len(g)) + 0.5) / ns
    shifted = np.interp(t - shift, t, g, left=0, right=0)
    if reg is None:
        h = np.ones_like(g)
    else:
        penalty = reg * np.max(g) ** 2
        h = np.minimum(limit, g * shifted / (shifted**2 + penalty))
    return g, shifted * h, h


def run(w, x, shape, periods, reg, lim, noise, seed):
    a = 8
    n = len(w)
    s = n // a
    ns = 256
    nx = len(x)
    l = ns * periods
    t = np.arange(l) / ns
    modes = np.exp(2j * np.pi * np.arange(n)[:, None] * t[None, :])
    native = x @ w.T @ modes
    actual = np.zeros((nx, l), complex)
    pump_energy = 0.0
    rng = np.random.default_rng(seed + 912)
    peak = 0.0
    max_slide = 0.0
    for port in range(s):
        q, u, pumps, table, _, _ = compile_rail(w, port, "dft", "padding")
        for c, mask in enumerate(pumps):
            cs = c if c < 4 else c - 8
            shift = -cs / (a * s)
            g, ampl, h = visit_window(shape, periods, ns, shift, reg, lim)
            max_slide = max(max_slide, abs(shift))
            coeff = np.zeros((nx, ns), complex)
            phases = table[c, :] * np.exp(1j * np.deg2rad(noise) * rng.normal())
            for j, qq in enumerate(q):
                coeff[:, (u - qq) % ns] += x[:, qq, None].conj() * mask * phases[j]
            raw = np.tile(np.fft.ifft(coeff, axis=-1) * ns, (1, periods))
            actual += raw * ampl
            pump_energy += np.sum(abs(mask) ** 2) * np.mean(h * h)
            peak = max(peak, float(np.max(h)))
    target = native * g
    proj = np.vdot(target, actual) / np.vdot(target, target)
    # Optional scalar gain adjustment is common to all weights and output times.
    return dict(
        untrimmed_field_rms=norm_error(actual, target),
        gain_db=float(20 * np.log10(abs(proj))),
        individually_normalized_rms=norm_error(actual / proj, target),
        pump_energy_relative_to_ideal_eight_visit=float(
            8 * pump_energy / np.sum(w * w)
        ),
        peak_pump_envelope_field_vs_flat=peak,
        absolute_shift_bound_in_comb_periods=max_slide,
        required_nonoverlap_guard_in_comb_periods=2 * max_slide,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", type=int, default=4)
    args = ap.parse_args()
    with args.out.open("w") as f:
        for idx in range(args.seeds):
            seed = 71217 + idx
            for label in ("dense", "anti", "positive", "orthogonal"):
                if idx and label in ("anti", "positive"):
                    continue
                w = target_matrix(64, label, seed)
                x = np.random.default_rng(seed + 2).choice([-1.0, 1.0], size=(8, 64))
                for shape, periods, reg, lim, noise in itertools.product(
                    ["hann", "sine"],
                    [1, 2],
                    [None, 0.0001, 0.001, 0.005, 0.02],
                    [1.5, 2.5],
                    [0, 2],
                ):
                    if reg is None and lim > 2:
                        continue
                    row = dict(
                        seed=seed,
                        matrix=label,
                        shape=shape,
                        periods=periods,
                        ridge=reg,
                        max_envelope=lim,
                        relative_guide_phase_sigma_deg=noise,
                        **run(w, x, shape, periods, reg, lim, noise, seed)
                    )
                    f.write(json.dumps(row) + "\n")
                    f.flush()


if __name__ == "__main__":
    main()
