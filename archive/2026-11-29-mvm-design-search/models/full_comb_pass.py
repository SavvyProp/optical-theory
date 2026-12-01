"""Screen the full 128 x 128, one-transit I/Q SFG limit at 0.5 Gvector/s.

python3 models/full_comb_pass.py --propagate requires NumPy and SciPy.
"""

import argparse
from dataclasses import replace
from math import sqrt

import numpy as np
from scipy.optimize import brentq

from coded_multirow import Layout, nonlinear, rms, verify
from multirow_energy import Tile, budget, observe, operands
from sfg_system import Design, N


LAYOUT = Layout(columns=N, stride=N // 2, group=N)
TILE = Tile(N, N, N, spacing_ghz=50 / LAYOUT.stride)
BASE = replace(Design(), slope_ratio=3., read_rms=.075, weight_efficiency=.125,
               gvectors_per_second=.5)


def electrical(d):
    return budget(TILE, d, isolated=True, quadrature_load=2.)


def simulate(d):
    b = electrical(d)
    rng = np.random.default_rng(11285)
    # Fixed sign conventions only; both real coefficients sharing a pump
    # address remain independently writable. Undo row signs at the receiver.
    input_signs = rng.choice([-1., 1.], N)
    row_signs = rng.choice([-1., 1.], N)

    def propagate(w, x, samples=32768, steps=24):
        z = nonlinear(LAYOUT, d, b, row_signs[:, None] * w, x, input_signs,
                      samples=samples, steps=steps)
        return row_signs * z

    factory_w, factory_x = operands(rng, 8)
    raw = propagate(factory_w, factory_x).real
    gain = np.sum(raw * (factory_x @ factory_w.T)) / np.sum(raw**2)
    print(f"Fixed gain from one separate factory program: {gain:.5f}")

    cases = (("nominal, 0 deg", 1., 0.), ("calibrated, 0 deg", gain, 0.),
             ("calibrated, 1 deg", gain, 1.), ("calibrated, 3 deg", gain, 3.))
    errors = {label: [] for label, _, _ in cases}
    targets = []
    for trial in range(6):
        w, x = operands(rng, 8)
        z = propagate(w, x)
        target = x @ w.T
        targets.append(np.sum(target**2))
        if trial == 0:
            fine = propagate(w, x[:1], samples=65536, steps=48)
            change = rms(fine-z[:1]) / rms(target[:1])
            assert change < .001
            print(f"Refined time grid and integration, relative field change {change:.3%}")
        for label, g, phase in cases:
            charge = observe(z, d, b, rng, phase)
            emitted = np.clip(g * charge + rng.normal(0, d.output_field_error, charge.shape),
                              -d.clip, d.clip)
            errors[label].append(np.sum((emitted - target)**2) / len(emitted))
    for label, values in errors.items():
        per_matrix = np.sqrt(np.array(values) / targets)
        pooled = sqrt(sum(values) / sum(targets))
        print(f"{label}: pooled restored RMS {pooled:.2%}, "
              f"matrix range {min(per_matrix):.2%} to {max(per_matrix):.2%}")

    repeated = np.full((N, N), 1 / sqrt(N))
    probes = np.stack((np.ones(N), (-1.)**np.arange(N)))
    aligned, null = propagate(repeated, probes, steps=96)
    refined = propagate(repeated, probes, samples=65536, steps=192)
    assert rms(refined - np.stack((aligned, null))) / sqrt(N) < .001
    print(f"All-positive, target {sqrt(N):.3f}: mean after noiseless drive "
          f"{np.clip(gain*aligned.real,-d.clip,d.clip).mean():.3f}")
    print(f"Alternating input, target 0: deterministic calibrated absolute RMS {rms(gain*null.real):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--propagate", action="store_true")
    args = parser.parse_args()
    verify(LAYOUT)
    print(f"{LAYOUT.rows} rows x {LAYOUT.columns} inputs; {LAYOUT.tones} complex pump tones, "
          f"{(LAYOUT.tones-1)*TILE.spacing_ghz/1000:.5f} THz span. One nonlinear transit.")
    for slope in (1 / 64, 1., 2., 3.):
        b = electrical(replace(BASE, slope_ratio=slope))
        print(f"Slope {slope:g}x at 1.28 ns: {b.total:.3f} fJ/MAC, {b.total*N*N/1000:.2f} pJ/vector")
    b = electrical(BASE)
    print(f"3x isolated rails: pump {b.pump:.3f}, restored carrier {b.regen:.3f}, LO {b.lo:.3f}, "
          f"RX/driver/control {b.electronic:.3f}, initial carrier/driver {b.initial:.3f} fJ/MAC")
    print(f"Port {b.port_photons:.0f} photons per unit tooth; matched gain t² {b.transfer:.6f}")
    threshold = brentq(lambda k: electrical(replace(BASE, slope_ratio=k)).total - 10, 1, 4)
    print(f"Isolated energy threshold: {threshold:.3f}x useful slope")
    for name, d in [
        ("40% source, 80% delivery, 3x field range and final hybrid on weight comb",
         replace(BASE, weight_efficiency=.4 * .8 / 9 * .5)),
        ("40% collection", replace(BASE, collection=.4)),
    ]:
        print(f"{name}: {electrical(d).total:.2f} isolated fJ/MAC")
    if args.propagate:
        simulate(BASE)


if __name__ == "__main__":
    main()
