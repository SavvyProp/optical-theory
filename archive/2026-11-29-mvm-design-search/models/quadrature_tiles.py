"""Four independently weighted 128-input SFG rows per visit, in a time-shared bank.

Run with --propagate to check the isolated operating point across held-out matrices.
"""
import argparse
from dataclasses import replace
from math import sqrt

import numpy as np
from scipy.optimize import brentq

from coded_multirow import Layout, nonlinear, rms, verify
from guide_schedule import Tile as ScheduleTile, allocate
from multirow_energy import Tile, budget, observe, operands
from sfg_system import Design, N


def routed_cost(b, data_db=.2, pump_db=.2, extra_pj=2.):
    """Hold internal fields fixed. Pay input loss on both identical comb ports."""
    data = 2 * b.regen * (10**(data_db / 10) - 1)
    pump = b.pump * (10**(pump_db / 10) - 1)
    return b.total + data + pump + extra_pj * 1000 / N**2


def measure(layout, design, ledger, visit_transmission=None):
    rng = np.random.default_rng(4637)
    noise_rng = np.random.default_rng(2594)
    input_signs = rng.choice([-1., 1.], N)
    row_signs = rng.choice([-1., 1.], N)

    def propagate(w, x, samples=1024, steps=24):
        signs = row_signs[:len(w)]
        z = nonlinear(layout, design, ledger, signs[:, None] * w, x, input_signs,
                      samples=samples, steps=steps, visit_transmission=visit_transmission)
        return signs * z

    w, x = operands(rng, 8)
    factory = propagate(w, x).real
    gain = np.sum(factory * (x @ w.T)) / np.sum(factory**2)
    print(f"One fixed charge-to-drive gain: {gain:.5f}")
    cases = ((1., 0.), (gain, 0.), (gain, 1.), (gain, 3.))
    squares = {case: [] for case in cases}
    targets = []
    for trial in range(6):
        w, x = operands(rng, 8)
        raw = propagate(w, x)
        target = x @ w.T
        targets.append(np.sum(target**2))
        if trial == 0:
            fine = propagate(w[:layout.group], x[:1], samples=2048, steps=48)
            refinement = rms(fine - raw[:1, :layout.group]) / rms(target[:1, :layout.group])
            assert refinement < .001
            print(f"Doubled grid and integration steps, RMS field change {refinement:.4%}")
        for g, phase in cases:
            charge = observe(raw, design, ledger, noise_rng, phase)
            drive = g * charge + noise_rng.normal(0, design.output_field_error, charge.shape)
            output = np.clip(drive, -design.clip, design.clip)
            squares[(g, phase)].append(np.sum((output - target)**2) / len(output))
    for (g, phase), errors in squares.items():
        per_matrix = np.sqrt(np.array(errors) / targets)
        print(f"gain {g:.5f}, LO {phase:g} degrees: "
              f"pooled {sqrt(sum(errors)/sum(targets)):.2%}, "
              f"matrix range {min(per_matrix):.2%}-{max(per_matrix):.2%}")
    w = np.full((N, N), 1 / sqrt(N))
    x = np.stack((np.ones(N), (-1.)**np.arange(N)))
    aligned, null = gain * propagate(w, x, samples=2048, steps=96).real
    print(f"Repeated positive rows: aligned target {sqrt(N):.2f}, "
          f"mean clipped noiseless output {np.clip(aligned,-design.clip,design.clip).mean():.3f}; "
          f"alternating-sign target 0, absolute deterministic RMS {rms(null):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows-per-copy", type=int, choices=(32, 64), default=64)
    parser.add_argument("--slope", type=float, default=8., help="useful slope at 40 ps / reference")
    parser.add_argument("--native-pump", action="store_true",
                        help="25%% net directly to a native complex comb, without the external I/Q hybrid")
    parser.add_argument("--propagate", action="store_true")
    args = parser.parse_args()
    if args.slope <= 0:
        parser.error("slope must be positive")
    layout = Layout(columns=N, stride=2, group=args.rows_per_copy)
    tile = Tile(layout.rows, N, layout.group, spacing_ghz=25.)
    design = replace(Design(), slope_ratio=args.slope, read_rms=.075,
                     weight_efficiency=.25 if args.native_pump else .125)
    verify(layout)
    groups = N // layout.group
    schedule = allocate(ScheduleTile("four independently weighted rows", N, layout.rows),
                        layout.group, frame_ps=1000, pitch_ps=1000 // groups)
    print(f"{layout.tones} pump teeth across {(layout.tones-1)*tile.spacing_ghz/1000:.3f} THz; "
          f"{schedule['visits']} visits/vector, {schedule['guides']} physical guides in one bank, "
          f"{schedule['row_channels']} balanced channels, {schedule['tmac_per_guide_s']:.3f} TMAC/s/guide")

    def ledger(d):
        return budget(tile, d, isolated=True, quadrature_load=2.)

    for slope in sorted({.5, 1., 4., 6., 8., args.slope}):
        b = ledger(replace(design, slope_ratio=slope))
        print(f"at {slope:g}x: unrolled {b.total:.3f}, folded {routed_cost(b):.3f} fJ/MAC")
    threshold = brentq(lambda s: routed_cost(ledger(replace(design, slope_ratio=s)))-10., .1, 100.)
    b = ledger(design)
    print(f"Folded isolated energy threshold {threshold:.3f}x")
    print(f"Port {b.port_photons:.0f} photons/unit tooth before extra routing, "
          f"transfer {b.transfer:.6f}, detected signal {b.signal:.2f} and LO {b.reference:.0f} photons.")
    print(f"Unrolled contributions in fJ/MAC: pump {b.pump:.3f}, output carrier {b.regen:.3f}, "
          f"LO {b.lo:.3f}, electronics/control {b.electronic:.3f}, input and driver {b.initial:.3f}")
    print(f"Folded {routed_cost(b)*N**2/1000:.2f} pJ/vector. With 1 dB data and .5 dB pump "
          f"routing loss: {routed_cost(b, 1., .5):.3f} fJ/MAC")
    for label, varied in [
        ("0.5 dB per hop", replace(design, hop_db=.5)),
        ("attenuating shaper, 40% source, 80% path, ±3 amplitude range",
         replace(design, weight_efficiency=design.weight_efficiency/.25 * .4 * .8 / 9)),
    ]:
        print(f"{label}: folded {routed_cost(ledger(varied)):.3f} fJ/MAC")
    if args.propagate:
        measure(layout, design, b)


if __name__ == "__main__":
    main()
