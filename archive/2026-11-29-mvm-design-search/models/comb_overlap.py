"""Wall-plug budget and signed field checks for a balanced comb-overlap MVM.

Run python3 models/comb_overlap.py with NumPy. Energies below are in fJ.
"""

import argparse
from dataclasses import dataclass, replace
from math import pi, sqrt

import numpy as np


@dataclass(frozen=True)
class Design:
    n: int = 128
    photon: float = 6.62607015e-34 * 299792458 / 1550e-9 * 1e15
    input_range: float = 3.5     # max source field / unit field
    weight_range: float = 3.5    # relative to 1/sqrt(n) coefficient
    comb_eff: float = 0.20       # wall to flat, usable unmodulated lines
    tx: float = 0.72             # peak power transmission to optical port
    data_path: float = 0.70      # excess fanout, hybrid and route transmission
    weight_path: float = 0.80    # row-comb port to diode, before QE
    qe: float = 0.85
    duty: float = 0.80           # 800 ps integration per 1 ns vector slot
    rx_electrons: float = 80.0   # rms difference charge, includes both resets
    rx_rms: float = 0.08         # absolute receiver RMS in ideal row RMS units
    rx_fj: float = 190.0         # integrate, reset, hold and analog voltage gain / row
    driver_fj: float = 70.0      # line driver at each encoded data coordinate
    cubic_drive: bool = False    # compensate the leading MZM curvature
    driver_rms: float = 0.0      # residual RMS drive error in field units
    shared_mw: float = 8.0       # reference/clock distribution and stabilization
    gvec_s: float = 1.0          # sustained vector rate, GHz


def budget(d, *, isolated=False):
    """Minimize illumination for the given isolated or repeated-stage boundary."""
    data_unit = d.photon * d.input_range**2 / (
        d.comb_eff * d.tx * d.duty * d.qe * d.data_path
    )
    weight_unit = d.photon * d.weight_range**2 / (
        d.comb_eff * d.tx * d.duty * d.qe * d.weight_path
    )
    # Input and output have the same field scale. Pay both at the ends of an
    # isolated calculation. Interior links consume one data launch per stage.
    data_price = (1 + int(isolated)) * data_unit
    c = 4 * d.rx_rms**2
    excess = d.rx_electrons**2 / d.n
    a = (1 + sqrt(weight_unit / data_price * (1 + c * excess))) / c
    b = (1 + sqrt(data_price / weight_unit * (1 + c * excess))) / c
    assert np.isclose((a + b + excess) / (4 * a * b), d.rx_rms**2)
    costs = {
        "output carrier": data_unit * a,
        "weight carriers": weight_unit * b,
        "receiver and hold": d.rx_fj / d.n,
        "output driver": d.driver_fj / d.n,
        "clock and locks": d.shared_mw * 1000 / (d.gvec_s * d.n**2),
    }
    if isolated:
        costs["initial carrier"] = data_unit * a
        costs["initial driver"] = d.driver_fj / d.n
    return a, b, costs


def signed_drive(y, d, drive_error=0.0):
    angle = y / d.input_range
    if d.cubic_drive:
        angle = angle + angle**3 / 6  # first two terms of arcsin(y/H)
    angle = np.clip(angle + drive_error / d.input_range, -pi / 2, pi / 2)
    return d.input_range * np.sin(angle)


def receive(d, x, w, a, b, rng):
    """Two Poisson counts for coherent operands, then integrated electronic noise."""
    ideal = x @ w.T
    diff_gain = 2 * sqrt(d.n * a * b)
    common = (a * np.sum(x**2, axis=1, keepdims=True)
              + b * d.n * np.sum(w**2, axis=1))
    plus = rng.poisson(np.maximum((common + diff_gain * ideal) / 2, 0))
    minus = rng.poisson(np.maximum((common - diff_gain * ideal) / 2, 0))
    counts = plus - minus + rng.normal(0, d.rx_electrons, ideal.shape)
    estimate = counts / diff_gain
    drive_error = rng.normal(0, d.driver_rms, ideal.shape) if d.driver_rms else 0.0
    return estimate, signed_drive(estimate, d, drive_error)


def relative_error(actual, target):
    return np.linalg.norm(actual - target) / np.linalg.norm(target)


def verify_interference(w, probes):
    """Directly integrate intensity differences over a comb period by quadrature."""
    width = w.shape[1]
    # Include phase coding shared by both beams; allow arbitrary signed rows.
    phase = np.exp(1j * 0.023 * np.arange(width)**2)
    samples = 2 * width
    weight_field = samples * np.fft.ifft(w * phase, n=samples)
    actual = []
    for x in probes:
        data_field = samples * np.fft.ifft(x * phase, n=samples)
        diff = abs(data_field + weight_field)**2 - abs(data_field - weight_field)**2
        actual.append(diff.mean(axis=1) / 4)
    np.testing.assert_allclose(actual, probes @ w.T, rtol=1e-12, atol=1e-12)


def gate_sensitivity(n):
    separation = np.arange(n)[:, None] - np.arange(n)
    # A rectangular gate with unit DC response, beginning at time zero.
    for duration_error_ps in (0.0, 0.1, 1.0):
        cycles = (800 + duration_error_ps) / 40
        arguments = separation * cycles
        gram = np.exp(1j * pi * arguments) * np.sinc(arguments)
        rms = np.linalg.norm(gram - np.eye(n)) / sqrt(n)
        worst = np.max(np.abs(np.linalg.eigvalsh(gram - np.eye(n))))
        print(f"  Gate length error {duration_error_ps:g} ps: complex RMS transfer error "
              f"{rms:.3%}, spectral norm {worst:.3%}")


def field_checks(d, a, b):
    rng = np.random.default_rng(1841)
    w = rng.uniform(-1, 1, (d.n, d.n))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    x = rng.uniform(-1, 1, (4096, d.n))
    x *= sqrt(d.n) / np.linalg.norm(x, axis=1, keepdims=True)
    assert abs(w).max() * sqrt(d.n) < d.weight_range
    assert abs(x).max() < d.input_range
    verify_interference(w, np.vstack((np.eye(d.n), x[:2])))
    target = x @ w.T
    estimate, output = receive(d, x, w, a, b, rng)
    # An independent ideal homodyne observer would add vacuum quadrature
    # variance 1/(4*S_port). Do not sample it again at an internal cascade link.
    print(f"  Receiver {relative_error(estimate, target):.2%}, "
          f"MZM alone {relative_error(signed_drive(target, d), target):.2%}, "
          f"delivered field {relative_error(output, target):.2%}")
    w2 = rng.uniform(-1, 1, w.shape)
    w2 /= np.linalg.norm(w2, axis=1, keepdims=True)
    _, second = receive(d, output, w2, a, b, rng)
    print(f"  Two fresh dense stages {relative_error(second, target @ w2.T):.2%}")

    # Program all rows alike. One signed input cancels, the other aligns.
    repeated = np.full_like(w, 1 / sqrt(d.n))
    x_stress = np.array([np.tile([-1., 1.], d.n // 2), np.ones(d.n)])
    verify_interference(repeated, x_stress)
    for label, probe in zip(("null", "aligned"), x_stress):
        outputs = receive(d, np.tile(probe, (128, 1)), repeated, a, b, rng)[1]
        expected = probe @ repeated[0]
        print(f"  {label}: target {expected:.4f}, mean {outputs.mean():.4f}, "
              f"absolute RMS {np.sqrt(np.mean((outputs - expected)**2)):.4f}")


def plot_weight_allowance(path, design):
    import matplotlib.pyplot as plt

    efficiencies = np.linspace(0.08, 0.35, 120)
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    for headroom, color in [(2.0, "#13745e"), (3.5, "#394e97")]:
        for isolated, style, boundary in [(True, "-", "Isolated"), (False, "--", "Repeated")]:
            allowance = []
            for efficiency in efficiencies:
                d = replace(design, weight_range=headroom, comb_eff=efficiency)
                allowance.append(10 - sum(budget(d, isolated=isolated)[2].values()))
            ax.plot(100 * efficiencies, allowance, style, color=color, lw=2,
                    label=f"{boundary}, weight headroom {headroom:g}×")
    ax.axhspan(-10, 0, color="#ebebeb", zorder=-1)
    ax.axhline(0, color="#292929", lw=1)
    ax.axvline(20, color="#818181", lw=0.8, ls=":")
    ax.set(xlim=(8, 35), ylim=(-5, 6.2), xlabel="Wall-to-flat-comb efficiency (%)",
           ylabel="Remaining fJ per fresh weight",
           title="Weight-setting allowance under 10 fJ/MAC")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="lower right", fontsize=8, framealpha=1, ncol=2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", metavar="PATH", help="save the source-efficiency sweep (Matplotlib)")
    args = parser.parse_args()
    design = Design()
    for isolated in (False, True):
        a, b, costs = budget(design, isolated=isolated)
        print("Isolated MVM" if isolated else "Repeated stage")
        print(f"  Detected photons/unit/tooth, data {a:.2f}, weight {b:.2f}")
        for key, value in costs.items():
            print(f"  {key:20s} {value:.3f} fJ/MAC")
        total = sum(costs.values())
        print(f"  {total:.3f} fJ/MAC, {total*design.n**2/1000:.2f} pJ/vector")
        port = design.n * a / (design.qe * design.data_path)
        row_port = design.n * b / (design.qe * design.weight_path)
        print(f"  Data port {port:.0f} photons/unit tooth, {design.n*port*design.photon/1000:.3f} pJ/vector; "
              f"weights {row_port:.0f} photons/unit-norm row")
        optical = sum(value for key, value in costs.items() if "carrier" in key)
        eta_min = design.comb_eff * optical / (10 - total + optical)
        print(f"  Minimum comb efficiency {eta_min:.2%}, additional energy available "
              f"for each fresh weight {10-total:.3f} fJ")
        field_checks(design, a, b)
    print("Sensitivity (re-optimize photons); repeated, isolated fJ/MAC")
    for label, d in [
        ("bounded dense weights, H_w=2", replace(design, weight_range=2)),
        ("2.8% source", replace(design, comb_eff=.028)),
        ("10% source", replace(design, comb_eff=.10)),
        ("5% readout", replace(design, rx_rms=.05)),
        ("150 e- noise", replace(design, rx_electrons=150)),
        ("100 Mvec/s + 8 mW steady controls", replace(design, gvec_s=.1)),
        ("sparse/high-peak weights", replace(design, weight_range=sqrt(design.n))),
        ("expanded linear range H=15", replace(design, input_range=15)),
    ]:
        totals = [sum(budget(d, isolated=i)[2].values()) for i in (False, True)]
        print(f"  {label:36s} {totals[0]:7.3f} {totals[1]:7.3f}")
    bounded = replace(design, weight_range=2)
    print("Bounded dense weights, isolated MVM field check")
    a, b, _ = budget(bounded, isolated=True)
    field_checks(bounded, a, b)
    print("Bounded dense weights with smaller carrier and cubic drive")
    corrected = replace(bounded, input_range=2.6, cubic_drive=True, driver_fj=100, driver_rms=.02)
    for eta in (.20, .10, .056):
        d = replace(corrected, comb_eff=eta)
        totals = [sum(budget(d, isolated=i)[2].values()) for i in (False, True)]
        print(f"  {eta:.1%} comb efficiency: {totals[0]:.3f} repeated, {totals[1]:.3f} isolated")
    a, b, _ = budget(corrected, isolated=True)
    field_checks(corrected, a, b)
    gate_sensitivity(design.n)
    if args.plot:
        plot_weight_allowance(args.plot, design)


if __name__ == "__main__":
    main()
