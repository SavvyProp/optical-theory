"""Comb-to-comb energy of the resident spatial crossbar. Python standard library."""

import argparse
import math
import random
from dataclasses import dataclass, replace


PHOTON_FJ = 6.62607015e-34 * 299792458 / 1.55e-6 * 1e15


@dataclass(frozen=True)
class Crossbar:
    width: int = 128
    photons: float = 110.0  # optical port photons for a unit field
    input_peak: float = 4.0  # input modulator bipolar range, in field units
    weight_peak: float = math.sqrt(3)  # sqrt(N) * max |W_ij| supported
    weighted_tree: bool = True  # otherwise use one signed cell per coefficient and a fixed combiner
    transmission: float = 0.25  # crossbar excess power transmission to consumer
    source_efficiency: float = 0.25  # electrical to usable, equalized comb
    detection: float = 0.64  # router transmission * quantum efficiency
    lo_electrons: float = 10000.0  # per balanced sample, both diodes combined
    enc_electrons: float = 40.0  # input-referred differential electronic noise
    weight_photons: float = 4096.0  # port photons for sqrt(N)*W = 1 on load
    input_writer_fj: float = 130.0  # per incoming x coordinate, standalone
    sampler_fj: float = 160.0  # analog receiver, sample/hold
    column_driver_fj: float = 120.0  # linearized bipolar comb modulator
    weight_writer_fj: float = 130.0  # coefficient transmitter, per load
    loader_electronics_fj: float = 20000.0  # capture, conversion, addressing, verify
    tree_compilation_fj: float = 100000.0  # row norms/angles, calibration lookup, per cell/load
    two_actuators_fj: float = 80000.0  # set field magnitude and phase
    shared_watts: float = 0.008  # clocks, locks, holding, monitoring, cooling
    rate: float = 1e9  # completed vectors/s during the active read burst
    load_seconds: float = 0.0001  # per matrix, no read overlap assumed
    reads_per_load: int = 1000000
    transfer_error: float = 0.015  # combined input writer/column analog residual
    weight_error: float = 0.015  # calibrated coefficient error as fraction of RMS weight
    phase_error: float = 0.020  # rad RMS residual of independent path phases
    node_angle_error: float = 0.006  # weighted tree, independent radians per stage
    node_phase_error: float = 0.008


def ledger(p):
    """Electrical fJ per useful real MAC for the full standalone tile."""
    n = p.width
    macs = n**2
    source = PHOTON_FJ / p.source_efficiency
    read_lo_fj = source * p.lo_electrons / p.detection
    update_fj_per_weight = (
        source * p.weight_photons * p.weight_peak**2 + p.weight_writer_fj
        + read_lo_fj + p.loader_electronics_fj + p.two_actuators_fj
        + p.shared_watts * p.load_seconds * 1e15 / macs
    )
    if p.weighted_tree:
        update_fj_per_weight += p.tree_compilation_fj
    carrier_penalty = 1 if p.weighted_tree else p.weight_peak**2
    return {
        "Input comb light and transmitter": (
            source * p.photons * p.input_peak**2 + p.input_writer_fj
        ) / n,
        "Input receiver reference light": read_lo_fj / n,
        "Analog sampler and column modulator drive": (p.sampler_fj + p.column_driver_fj) / n,
        "Carrier through crossbar to output comb": (
            source * p.photons * p.input_peak**2 * carrier_penalty / p.transmission
        ),
        "Clocks, locks, monitors, holding and cooling": p.shared_watts * 1e15 / (p.rate * macs),
        "Weight capture, programming and load time": update_fj_per_weight / p.reads_per_load,
    }


def receiver_variance(p, photons):
    """Absolute quadrature readout variance for a unit-RMS input field."""
    signal = p.detection * photons
    lo = p.lo_electrons
    return (signal + lo + p.enc_electrons**2) / (4 * signal * lo)


def error_budget(p):
    """First-order RMS ensemble errors, unit RMS input and mean unit row norm."""
    input_variance = receiver_variance(p, p.photons)
    coef_variance = receiver_variance(p, p.weight_photons)
    if p.weighted_tree:
        coef_variance += math.log2(p.width) * (p.node_angle_error**2 + p.node_phase_error**2)
    else:
        coef_variance += p.weight_error**2 + p.phase_error**2
    field_variance = input_variance + coef_variance + p.transfer_error**2
    # The readout projects onto the real quadrature. Counting the full phase
    # residual at both boundaries is conservative to first order.
    return math.sqrt(field_variance), math.sqrt(field_variance + input_variance)


def projected_row(weights, rng=None, angle_error=0, phase_error=0):
    """Build the transfer of a binary tree using its physical two-input rotations."""
    if not weights or len(weights) & (len(weights) - 1):
        raise ValueError("binary tree requires a power-of-two row width")

    def branch(start, size):
        if size == 1:
            return weights[start], [1.0]
        half = size // 2
        left, left_row = branch(start, half)
        right, right_row = branch(start + half, half)
        norm = math.hypot(left, right)
        angle = math.atan2(right, left)
        phase = 0
        if rng is not None:
            angle += rng.gauss(0, angle_error)
            phase = rng.gauss(0, phase_error)
        node_field = complex(math.cos(phase), math.sin(phase))
        left_field = math.cos(angle) * node_field
        right_field = math.sin(angle) * node_field
        return norm, [left_field * c for c in left_row] + [right_field * c for c in right_row]

    norm, row = branch(0, len(weights))
    # A final variable coupler scales the port amplitude for short or zero rows.
    # At width one the leaf itself can carry a sign.
    gain = max(-1.0, min(1.0, norm))
    return [gain * coefficient for coefficient in row]


def field_trial(p, vectors=64, *, seed=12825, gaussian_link=False):
    """Check the explicit splitter/weights/combiner and noisy complex output."""
    rng = random.Random(seed)
    next_drive_rng = random.Random(seed + 1)
    n = p.width
    root_n = math.sqrt(n)
    bank = []
    physical_bank = []
    noisy_bank = []
    ideal_peak = p.weight_peak / root_n
    capture_variance = receiver_variance(p, p.weight_photons)
    sigma_w = math.sqrt(capture_variance + (0 if p.weighted_tree else p.weight_error**2)) / root_n
    for _ in range(n):
        row = [rng.uniform(-ideal_peak, ideal_peak) for _ in range(n)]
        norm = max(1.0, math.sqrt(sum(w*w for w in row)))
        row = [w / norm for w in row]
        bank.append(row)
        if p.weighted_tree:
            physical_bank.append(projected_row(row))
            captured = [w + rng.gauss(0, sigma_w) for w in row]
            noisy_bank.append(projected_row(captured, rng, p.node_angle_error, p.node_phase_error))
            continue
        physical_bank.append([w / ideal_peak for w in row])
        calibrated = []
        for w in row:
            realized = max(-1.0, min(1.0, (w + rng.gauss(0, sigma_w)) / ideal_peak))
            phase = rng.gauss(0, p.phase_error)
            calibrated.append(realized * complex(math.cos(phase), math.sin(phase)))
        noisy_bank.append(calibrated)

    carrier_penalty = 1 if p.weighted_tree else p.weight_peak**2
    source_photons_per_tooth = p.photons * n * p.input_peak**2 * carrier_penalty / p.transmission
    # Split source across columns, pass through their modulators and weight
    # cells, project into one port per row, then apply excess path loss.
    split_field = math.sqrt(source_photons_per_tooth / n)
    output_scale = math.sqrt(p.transmission / p.photons)
    if not p.weighted_tree:
        output_scale /= root_n
    sigma_x = math.sqrt(receiver_variance(p, p.photons))
    detected_signal = p.detection * p.photons
    exact_sq = field_sq = receiver_sq = target_sq = 0.0
    next_drive_sq = next_clip_sq = 0.0
    source_clips = next_clips = 0
    for _ in range(vectors):
        if gaussian_link:
            x = [rng.gauss(0, 1) for _ in range(n)]
        else:
            x = [rng.uniform(-math.sqrt(3), math.sqrt(3)) for _ in range(n)]
        clean_columns = [split_field * value / p.input_peak for value in x]
        noisy_columns = []
        for value in x:
            transmitted = max(-p.input_peak, min(p.input_peak, value))
            source_clips += abs(value) > p.input_peak
            noise = sigma_x
            if gaussian_link:
                noise = math.sqrt((detected_signal * transmitted**2 + p.lo_electrons + p.enc_electrons**2)
                                  / (4 * detected_signal * p.lo_electrons))
            captured = transmitted + rng.gauss(0, noise) + rng.gauss(0, p.transfer_error)
            noisy_columns.append(split_field * max(-1.0, min(1.0, captured / p.input_peak)))
        for row, cells, imperfect in zip(bank, physical_bank, noisy_bank):
            target = sum(w * v for w, v in zip(row, x))
            ideal = output_scale * sum(w * v for w, v in zip(cells, clean_columns))
            output = output_scale * sum(w * v for w, v in zip(imperfect, noisy_columns))
            # For the complex output field use its full distance from the
            # real target. The next homodyne measures its real projection.
            read_variance = (
                detected_signal * abs(output)**2 + p.lo_electrons + p.enc_electrons**2
            ) / (4 * detected_signal * p.lo_electrons)
            readout = output.real + rng.gauss(0, math.sqrt(read_variance))
            target_sq += target**2
            exact_sq += abs(ideal - target)**2
            field_sq += abs(output - target)**2
            receiver_sq += (readout - target)**2
            if gaussian_link:
                next_voltage = readout + next_drive_rng.gauss(0, p.transfer_error)
                next_encoded = max(-p.input_peak, min(p.input_peak, next_voltage))
                next_clips += abs(next_voltage) > p.input_peak
                next_clip_sq += (next_encoded - next_voltage)**2
                next_drive_sq += (next_encoded - target)**2
    if gaussian_link:
        return (target_sq, field_sq, receiver_sq, next_drive_sq, next_clip_sq, source_clips, next_clips)
    return tuple(math.sqrt(error / target_sq) for error in (exact_sq, field_sq, receiver_sq))


def gaussian_link_check(p):
    # Four independently programmed trees, 512 Gaussian inputs per tree.
    runs = [field_trial(p, 512, seed=seed, gaussian_link=True) for seed in (26, 53, 79, 107)]
    target, field, receiver, next_drive, clip_cost, source_clips, next_clips = map(sum, zip(*runs))
    coordinates = len(runs) * 512 * p.width
    print(f"Gaussian link, {coordinates:,} coordinates: source clipping {source_clips/coordinates:.3%}, "
          f"next column clipping {next_clips/coordinates:.3%}")
    print("Gaussian link RMS, complex port / receiver / next column / clip change alone: "
          + " / ".join(f"{math.sqrt(error / target):.3%}" for error in (field, receiver, next_drive, clip_cost)))


def report(p, simulate, gaussian_link):
    entries = ledger(p)
    total = sum(entries.values())
    for name, fj in entries.items():
        print(f"{name:44s} {fj:10.4f} fJ/MAC")
    print(f"Total {total:.4f} fJ/MAC, {total * p.width**2 / 1000:.2f} pJ/vector")
    update = entries["Weight capture, programming and load time"] * p.reads_per_load
    fixed = total - update / p.reads_per_load
    if fixed < 10:
        print(f"Minimum integer reads per load for <10 fJ/MAC: {math.floor(update / (10 - fixed)) + 1:,}")
    else:
        print("Resident read alone exceeds the target.")
    print("Linear-range ensemble RMS field at port / incl. next receiver: %.2f%% / %.2f%%"
          % tuple(100 * value for value in error_budget(p)))
    if simulate:
        print("Trial relative RMS, ideal / field / next receiver: %.2e / %.2f%% / %.2f%%"
              % tuple(v if i == 0 else 100*v for i, v in enumerate(field_trial(p))))
    if gaussian_link:
        gaussian_link_check(p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", action="store_true", help="run seeded dense field check")
    parser.add_argument("--gaussian-link", action="store_true", help="simulate clipping through next column encoding")
    parser.add_argument("--input-peak", type=float, default=4)
    parser.add_argument("--photons", type=float, default=110)
    parser.add_argument("--lo-electrons", type=float, default=10000)
    parser.add_argument("--enc-electrons", type=float, default=40)
    parser.add_argument("--reuse", type=int, default=1000000)
    parser.add_argument("--source-efficiency", type=float, default=0.25)
    parser.add_argument("--fixed-combiner", action="store_true", help="signed cells and equal fan-in")
    parser.add_argument("--transmission", type=float, help="default 0.25 for weighted tree, 0.5 for fixed combiner")
    parser.add_argument("--weight-peak", type=float, default=math.sqrt(3))
    parser.add_argument("--rate", type=float, default=1e9)
    args = parser.parse_args()
    if min(args.reuse, args.photons, args.rate, args.input_peak, args.weight_peak, args.lo_electrons) <= 0:
        parser.error("reuse, photons, rate, peaks and LO electrons must be positive")
    if args.enc_electrons < 0:
        parser.error("electronic noise must be nonnegative")
    transmission = args.transmission
    if transmission is None:
        transmission = 0.5 if args.fixed_combiner else 0.25
    if not 0 < args.source_efficiency <= 1 or not 0 < transmission <= 1:
        parser.error("efficiency and transmission must lie in (0, 1]")
    report(replace(Crossbar(), photons=args.photons, lo_electrons=args.lo_electrons,
                   enc_electrons=args.enc_electrons, reads_per_load=args.reuse,
                   source_efficiency=args.source_efficiency, transmission=transmission,
                   weighted_tree=not args.fixed_combiner, input_peak=args.input_peak,
                   weight_peak=args.weight_peak, rate=args.rate), args.simulate, args.gaussian_link)
