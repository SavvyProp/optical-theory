"""Energy and field checks for row-selective, phase-conjugating parametric gain.

Run from the project root with Python 3. No external packages are required.
Energies at optical ports are in pJ. Ledger entries are electrical fJ/MAC.
"""

from argparse import ArgumentParser
from dataclasses import dataclass
from math import asinh, fsum, hypot, isclose, log, sinh, sqrt, tanh
from random import Random


N = 128
SIGNAL_PHOTON_PJ = 6.62607015e-34 * 299792458 / 1.54e-6 * 1e12
PUMP_PHOTON_PJ = 2 * SIGNAL_PHOTON_PJ


@dataclass(frozen=True)
class Design:
    input_transmission: float = 0.8  # excess path transmission before row gain
    output_transmission: float = 0.8  # includes polarization routing and WDM
    pump_efficiency: float = 0.25
    data_efficiency: float = 0.40
    field_noise: float = 0.07
    rate_gvec_s: float = 1.0
    control_mw: float = 10.0
    comb_gain: float = 100.0     # power gain in one amplifier after the WDM mux
    amplifier_mw: float = 50.0   # total electrical allocation at specified load
    inversion_factor: float = 1.58  # ~5 dB high-gain noise figure
    data_drive_fj: float = 50.0  # per freshly encoded coordinate
    weight_drive_fj: float = 1.0  # per freshly encoded control, optimistic
    reuse: int = 1                # optical pump pulses are always replenished

    @property
    def idler_gain(self):
        return N / (self.input_transmission * self.output_transmission * self.comb_gain)

    @property
    def r(self):
        return asinh(sqrt(self.idler_gain))

    @property
    def photons(self):
        row_noise = self.comb_gain * self.output_transmission * self.idler_gain
        amp_noise = self.inversion_factor * (self.comb_gain - 1)
        return (1 + 2 * (row_noise + amp_noise)) / (4 * self.field_noise**2)

    def ledger(self, coupling):
        energy = self.r**2 / coupling
        return {
            "row weight light": 1000 * energy / (N * self.pump_efficiency),
            "data light": 1000 * self.photons * SIGNAL_PHOTON_PJ / (N * self.data_efficiency),
            "control and locking": 1000 * self.control_mw / (self.rate_gvec_s * N**2),
            "shared amplifier": 1000 * self.amplifier_mw / (self.rate_gvec_s * N**2),
            "data drives": self.data_drive_fj / N,
            "weight programming": self.weight_drive_fj * (N + 1) / (N * self.reuse),
        }

    def pump_noise(self, energy):
        # First-order coherent pump quadrature fluctuations for a full real row.
        radial_gain = self.r / tanh(self.r)
        return sqrt((N - 1 + radial_gain**2) / (4 * energy / PUMP_PHOTON_PJ))


def propagate(r, load, overlap, steps=96):
    """Final idler / sqrt(initial pump photons), including trilinear back-action.

    All fields are real. load = total row signal photons / total pump photons.
    overlap = inner product of the two unit-normalized row-mode vectors.
    Integrate u'' = (1 - load - 2u²)u from u=0 and u'=sqrt(load)*overlap.
    """
    u, slope = 0.0, sqrt(load) * overlap
    initial_slope = slope
    ds = r / steps

    def acceleration(value):
        return (1 - load - 2 * value**2) * value

    for _ in range(steps):
        k1, k2 = slope, acceleration(u)
        m1, m2 = slope + ds * k2 / 2, acceleration(u + ds * k1 / 2)
        n1, n2 = slope + ds * m2 / 2, acceleration(u + ds * m1 / 2)
        p1, p2 = slope + ds * n2, acceleration(u + ds * n1)
        u += ds * (k1 + 2 * m1 + 2 * n1 + p1) / 6
        slope += ds * (k2 + 2 * m2 + 2 * n2 + p2) / 6
    invariant = slope**2 - (1 - load) * u**2 + u**4
    assert isclose(invariant, initial_slope**2, rel_tol=5e-6, abs_tol=1e-9)
    assert abs(u) <= 1 + 1e-8
    return u


def dot(lhs, rhs):
    return fsum(x * y for x, y in zip(lhs, rhs))


def unit_vector(rng):
    gaussian = [rng.gauss(0, 1) for _ in range(N)]
    norm = sqrt(dot(gaussian, gaussian))
    return [x / norm for x in gaussian]


def stress(design, coupling):
    energy = design.r**2 / coupling
    pump_photons = energy / PUMP_PHOTON_PJ
    load = design.input_transmission * design.photons / pump_photons
    scale = sqrt(design.comb_gain * design.output_transmission * pump_photons / design.photons)

    def field(overlap):
        return scale * propagate(design.r, load, overlap)

    # An arbitrary row program gains the extra vacuum coordinate needed to
    # keep the programmed norm fixed. Check signs and unequal row norms.
    assert field(0) == 0
    rng = Random(762193)
    rows = [unit_vector(rng) for _ in range(N)]
    inputs = [unit_vector(rng) for _ in range(16)]  # x = sqrt(N) * unit input
    error_power = target_power = 0.0
    for x in inputs:
        for row in rows:
            overlap = dot(row, x)
            target = sqrt(N) * overlap
            linear = scale * sinh(design.r) * sqrt(load) * overlap
            assert isclose(target, linear, rel_tol=1e-13, abs_tol=1e-14)
            error_power += (field(overlap) - target)**2
            target_power += target**2
    overlap = dot(rows[0], inputs[0]) * 0.37
    assert isclose(scale * sinh(design.r) * sqrt(load) * overlap, sqrt(N) * overlap)
    aligned_error = abs(field(1) / sqrt(N) - 1)
    assert isclose(field(1), scale * propagate(design.r, load, 1, 192), rel_tol=1e-7)
    return sqrt(error_power / target_power), aligned_error


def positive(text):
    value = float(text)
    if not (0 < value < float("inf")):
        raise ValueError("expected a finite positive number")
    return value


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--coupling", type=positive, default=10, help="useful r²/pJ per row")
    parser.add_argument("--row-only", action="store_true", help="supply all gain in the row guides")
    parser.add_argument("--gain", type=positive, default=100, help="net shared power gain (linear)")
    parser.add_argument("--amp-mw", type=positive, default=50, help="total shared amplifier electrical mW")
    parser.add_argument("--rate", type=positive, default=1, help="aggregate Gvectors/s")
    parser.add_argument("--rms", type=positive, default=0.07, help="real-quadrature noise allocation")
    parser.add_argument("--reuse", type=int, default=1, help="vectors per weight setting")
    args = parser.parse_args()
    if args.reuse < 1:
        parser.error("--reuse must be a positive integer")
    if args.gain < 1:
        parser.error("--gain must be at least one")
    d = Design(rate_gvec_s=args.rate, field_noise=args.rms, reuse=args.reuse,
               comb_gain=1.0 if args.row_only else args.gain,
               amplifier_mw=0.0 if args.row_only else args.amp_mw)
    print(f"Shared power gain={d.comb_gain:g}, row g={d.idler_gain:.2f}, r={d.r:.4f}, "
          f"photons per unit tooth={d.photons:.1f}")
    print(f"Input and mean coherent output energy={N*d.photons*SIGNAL_PHOTON_PJ:.4f} pJ/vector")
    budget = d.ledger(args.coupling)
    for key, value in budget.items():
        print(f"{key:22s} {value:8.4f} fJ/MAC")
    total = sum(budget.values())
    print(f"Total {total:.4f} fJ/MAC = {total*N*N/1000:.3f} pJ/vector")
    supplied = budget["control and locking"] + budget["shared amplifier"]
    print(f"Already-supplied shaped optical operands: incremental core {supplied:.4f} fJ/MAC")
    amp_limit = (10 - total + budget["shared amplifier"]) * d.rate_gvec_s * N**2 / 1000
    if amp_limit > 0 and d.comb_gain > 1:
        print(f"10 fJ/MAC boundary: shared amplifier < {amp_limit:.2f} mW")
    headroom = 10 - (total - budget["row weight light"])
    if headroom > 0:
        max_pump = headroom * N * d.pump_efficiency / 1000
        print(f"10 fJ/MAC boundary: {max_pump:.4f} pJ/row, coupling > {d.r**2/max_pump:.2f}/pJ")
    else:
        print("Overhead alone exhausts the energy target.")
    femtosecond_proxy = (log(1000) / 2)**2 / 1.2
    for k in sorted({femtosecond_proxy, args.coupling}):
        energy = d.r**2 / k
        random_error, aligned_error = stress(d, k)
        quantum_and_pump = hypot(d.field_noise, d.pump_noise(energy))
        print(f"coupling={k:.2f}/pJ: {energy:.4f} pJ/row, {sum(d.ledger(k).values()):.3f} fJ/MAC, "
              f"pump-shape noise {d.pump_noise(energy):.3%}, field error from back-action "
              f"{random_error:.3%} random / {aligned_error:.2%} aligned, "
              f"random combined {hypot(quantum_and_pump, random_error):.2%}")
    aligned_min = PUMP_PHOTON_PJ * (N * d.photons / (d.output_transmission*d.comb_gain) + d.idler_gain)
    print(f"Pump photons alone require {aligned_min:.4f} pJ/row for an aligned unit row.")
    aligned_output = N**2 * d.photons * SIGNAL_PHOTON_PJ
    print(f"All-aligned coherent output {aligned_output:.2f} pJ/vector "
          f"({aligned_output*d.rate_gvec_s:.2f} mW).")


if __name__ == "__main__":
    main()
