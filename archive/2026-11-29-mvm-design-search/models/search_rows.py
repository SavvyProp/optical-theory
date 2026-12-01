"""Evaluate fresh-weight, multi-pass SFG row banks at matched precision and I/O.

Each trial checks a full square matrix by propagating coherent comb waveforms,
including pump and data depletion, accumulated routing loss and balanced detection.
The default external port is signed at 50 GHz with field range ±3. The input and output
use the same packet duration for a given geometry. Counts are installed blocks
and hold cells, not transistor counts or an area estimate. CLI --test checks the
analytic nonlinear solver against the archived Runge-Kutta integrator.
"""

import argparse
from dataclasses import replace
from functools import lru_cache
from math import ceil, gcd, log2, sqrt

import numpy as np

from coded_multirow import Layout, verify
from interleaved_ring import RealRowTile
from multirow_energy import Tile, budget, observe, operands, verify_encoding
from optimization_workload import challenge_cases, dense_case
from pump_reuse import empty_idler_mix, verify_solver
from sfg_system import COUPLING, Design, N, to_spectrum, to_time


# A 35 mm guide and n_g=2.2 give ~257 ps flight. The added time per
# complete loop allows a switch/delay outside the nonlinear sections.
FLIGHT_PS = 260
SWITCH_SETTLE_PS = 160
RETURN_MARGIN_PS = 200
ROUTE_PJ = 2.0


def timing(rows, group, stations, topology, rate, duration, n=N):
    """Return the collision-free schedule, or None if optical slots overlap."""
    copies, visits = n // group, group // rows
    frame = round(1000 / rate)
    if topology == "straight":
        if stations != visits:
            return None
        pitch = frame / copies
        if pitch < duration + (SWITCH_SETTLE_PS if copies > 1 else 0):
            return None
        # Visit v of group g is read at a fixed latency from its injection.
        times = [g * pitch + (v + 1) * FLIGHT_PS for g in range(copies) for v in range(visits)]
        guides, rings, laps, trip = visits, 0, 1, 0
    else:
        laps = visits // stations
        if laps < 2 or visits % stations:
            return None
        pitch = frame / laps
        if pitch < duration + SWITCH_SETTLE_PS:
            return None
        # A coprime multiple of the slot time visits every residue exactly once
        # before the input packet is replaced by the correct subsequent frame.
        slots = ceil((stations * FLIGHT_PS + RETURN_MARGIN_PS) / pitch)
        while gcd(slots, laps) != 1:
            slots += 1
        trip = slots * pitch
        times = [
            (v // stations) * trip + (v % stations + 1) * FLIGHT_PS
            for _ in range(copies)
            for v in range(visits)
        ]
        guides, rings = stations * copies, copies
    last = max(times)
    holds = rows * sum(max(1, ceil((last - t) / frame)) for t in times)
    return dict(
        guides=guides,
        rings=rings,
        laps=laps,
        trip_ps=trip,
        slot_ps=pitch,
        holds=holds,
        latency_ps=last,
    )


def geometry(encoding, rows, data_pitch_ghz=50.):
    stride = rows if encoding == "real" else rows // 2
    return stride, data_pitch_ghz / stride, 1000 * stride / data_pitch_ghz


@lru_cache(maxsize=1)
def schedules():
    choices = []
    for encoding, widths in [("real", (2, 4)), ("iq", (2, 4, 8))]:
        for rows in widths:
            _, _, duration = geometry(encoding, rows)
            for group in (16, 32, 64, 128):
                for rate in (0.25, 0.5, 1.0):
                    for topology in ("ring", "straight"):
                        for stations in (1, 2, 4, 8, 16, 32, 64):
                            if timing(rows, group, stations, topology, rate, duration):
                                choices.append((encoding, rows, group, rate, topology, stations))
    return choices


SCHEDULE_KEYS = ("encoding", "rows", "group", "rate", "topology", "stations")


@lru_cache(maxsize=64)
def capacity_schedules(dimension, data_pitch_ghz, pump_teeth_limit, max_pump_span_thz, rate=1.):
    """Full-column schedules subject to the available pump lines and occupied span."""
    if dimension < 2 or dimension & (dimension - 1) or min(
        data_pitch_ghz, pump_teeth_limit, max_pump_span_thz, rate
    ) <= 0:
        raise ValueError("Use a power-of-two dimension and positive physical limits.")
    choices = []
    for encoding in ("real", "iq"):
        rows = 1 if encoding == "real" else 2
        while rows <= dimension:
            stride, pitch, duration = geometry(encoding, rows, data_pitch_ghz)
            teeth = stride * (dimension - 1) + rows
            if teeth > pump_teeth_limit:
                break
            if (teeth - 1) * pitch <= 1000 * max_pump_span_thz + 1e-9:
                group = rows
                while group <= dimension:
                    visits = group // rows
                    for level in range(visits.bit_length()):
                        stations = 1 << level
                        topology = "straight" if stations == visits else "ring"
                        if timing(rows, group, stations, topology, rate, duration, dimension):
                            choices.append(dict(encoding=encoding, rows=rows, group=group,
                                                rate=rate, topology=topology, stations=stations,
                                                dimension=dimension, data_pitch_ghz=data_pitch_ghz))
                    group *= 2
            rows *= 2
    return tuple(choices)


READ_RMS = tuple(np.arange(45, 106, 3) / 1000)
POWER_SCALES = (0.5, 0.63, 0.79, 0.9, 1.0, 1.12, 1.26, 1.59, 2.0)


def propose(rng, parent=None):
    """Draw or mutate a physically scheduled configuration; all values are JSON-safe."""
    choices = schedules()
    if parent is None:
        schedule = choices[int(rng.integers(len(choices)))]
        config = dict(zip(SCHEDULE_KEYS, schedule))
        config.update(
            slope=float(rng.choice((1.0, 4.0))),
            read_rms=float(rng.choice(READ_RMS)),
            power_scale=float(rng.choice(POWER_SCALES)),
            calibration=str(rng.choice(("global", "depth"))),
        )
        return config
    config = dict(parent)
    move = rng.choice(
        ("schedule", "read", "power", "calibration", "slope"), p=(0.35, 0.23, 0.24, 0.12, 0.06)
    )
    if move == "schedule":
        old = tuple(config[k] for k in SCHEDULE_KEYS)
        nearby = [sc for sc in choices if 1 <= sum(x != y for x, y in zip(sc, old)) <= 2]
        config.update(zip(SCHEDULE_KEYS, nearby[int(rng.integers(len(nearby)))]))
    elif move == "read":
        config["read_rms"] = float(rng.choice(READ_RMS))
    elif move == "power":
        config["power_scale"] = float(rng.choice(POWER_SCALES))
    elif move == "calibration":
        config["calibration"] = "depth" if config["calibration"] == "global" else "global"
    else:
        config["slope"] = 4.0 if config["slope"] == 1.0 else 1.0
    return config


@lru_cache(maxsize=16)
def spectral_map(encoding, rows, n=N, split=False):
    stride, _, _ = geometry(encoding, rows)
    if encoding == "iq":
        verify(Layout(n, stride, n, split_readout=split, dimension=n))
    else:
        verify_encoding(RealRowTile(rows, n, n, dimension=n))
    inputs = stride * np.arange(n)
    outputs = inputs[-1] + np.arange(rows) % (stride if split else rows)
    addresses = outputs[:, None] - inputs
    tones = int(outputs.max() + 1)
    # Conservative sampling supports nonlinear spectral broadening. Refinement
    # for both encodings is checked by --test, and per-finalist by validate.
    samples = 1 << (2 * (tones + int(inputs[-1])) - 1).bit_length()
    return inputs, outputs, addresses, tones, samples


def ledger(config):
    n = config.get("dimension", N)
    e, rows, group, rate, top, stations = (config[k] for k in SCHEDULE_KEYS)
    _, pitch, duration = geometry(e, rows, config.get("data_pitch_ghz", 50.))
    sched = timing(rows, group, stations, top, rate, duration, n)
    if sched is None:
        raise ValueError("Timing-infeasible or malformed row schedule.")
    tile = Tile(rows, n, group, pitch, n)
    visits = np.arange(tile.visits)
    return_count = visits // stations if top == "ring" else np.zeros_like(visits)
    power = 10 ** (-(config.get("hop_db", 0.2) * visits + config.get("return_db", 0.2) * return_count) / 10)
    # Straight-bank merger or loop entrance and the prepared pump injection
    # each spend 0.2 dB. Extra levels of data temporal/spatial fanout spend
    # another 0.2 dB each. Unit-energy splitting itself is inside budget().
    copies = n // group
    data_db = 0.2 * max(1, ceil(log2(copies)))
    d = replace(
        Design(),
        slope_ratio=config["slope"],
        collection=Design().collection * (.5 if config.get("projection")=="single" else 1.),
        clip=config.get("clip",3.),
        read_rms=config["read_rms"],
        gvectors_per_second=rate,
        input_transmission=0.85 * 10 ** (-data_db / 10),
        weight_efficiency=0.25 * 10 ** (-0.2 / 10),
    )
    b = budget(
        tile, d, isolated=True, quadrature_load=2.0 if e == "iq" else 1.0, visit_transmission=power,
        input_headroom=config.get("input_headroom"),
    )
    factor = config["power_scale"]
    # Adjust pump-to-data balance without changing the weak useful field or LO
    # precision. The initial driver is a fixed rail; only the carrier rescales.
    b = replace(
        b,
        transfer=b.transfer * factor,
        pump=b.pump * factor,
        initial=b.initial + (b.initial-d.driver_fj_per_row/n) * (1 / factor - 1),
        regen=b.regen / factor,
        port_photons=b.port_photons / factor,
    )
    return sched, tile, d, b, np.sqrt(power)


def propagate(config, tile, d, b, amplitudes, w, x, signs_x, signs_y, refine=False):
    """Exact empty-idler three-wave solution at each time sample and fresh row tile."""
    n = tile.dimension
    e = config["encoding"]
    inputs, outputs, addresses, _, samples = spectral_map(e, tile.rows, n, config.get("projection")=="single")
    samples *= 2 if refine else 1
    copies = n // tile.group
    scale = sqrt(b.signal / (d.collection * b.transfer))
    spectrum = np.zeros((len(x), samples), complex)
    spectrum[:, inputs] = scale * signs_x * x
    data = np.broadcast_to(to_time(spectrum, samples), (copies, len(x), samples))
    weights = (w * signs_y[:, None] * signs_x).reshape(copies, tile.visits, tile.rows, n)
    if config.get("weight_bits"):
        from weight_precision import staged
        packet = weights.reshape(copies,tile.visits,tile.rows*n)
        packet = staged(packet,amplitudes**2,config["weight_bits"],config.get("quantizer","fixed"),1.)
        weights = packet.reshape(weights.shape)
    z = np.zeros((len(x), copies, tile.visits, tile.rows), complex)
    coupling = COUPLING * sqrt(d.slope_ratio)
    pump_scale = sqrt(b.transfer) / coupling
    for v in range(tile.visits):
        pump = np.zeros((copies, samples), dtype=complex)
        if e == "iq":
            half = tile.rows // 2
            pump.real[:, addresses[:half]] = weights[:, v, :half]
            pump.imag[:, addresses[half:]] = weights[:, v, half:]
        else:
            pump[:, addresses] = weights[:, v]
        field = to_time(pump, samples)[:, None, :] * (pump_scale / amplitudes[v])
        data, _, idler = empty_idler_mix(data, field, coupling)
        sel = to_spectrum(idler)[..., outputs]
        if e == "iq":
            sel[..., half:] *= -1j
        z[:, :, v] = np.swapaxes(sel, 0, 1)
        if v + 1 < tile.visits:
            data *= amplitudes[v + 1] / amplitudes[v]
    return signs_y * z.reshape(len(x), n) / (scale * sqrt(b.transfer))


def factory(config, tile, d, b, amplitudes, rng, vectors):
    """Fit readout gains on one panel; keep phases and gains fixed thereafter."""
    n = tile.dimension
    phase_rng = np.random.default_rng(2596)
    sx = phase_rng.choice([-1.0, 1.0], n)
    sy = phase_rng.choice([-1.0, 1.0], n)

    def run(w, x, refine=False):
        return propagate(config, tile, d, b, amplitudes, w, x, sx, sy, refine)

    w, x = operands(rng, vectors * 2, n)
    raw = run(w, x).real
    truth = x @ w.T
    if config["calibration"] == "global":
        gain = np.sum(raw * truth) / np.sum(raw**2)
    else:
        shape = (len(x), n // tile.group, tile.visits, tile.rows)
        numerator = np.sum((raw * truth).reshape(shape), axis=(0, 1, 3))
        denominator = np.sum((raw**2).reshape(shape), axis=(0, 1, 3))
        gain = np.tile(np.repeat(numerator / denominator, tile.rows), n // tile.group)
    return run, gain, sx, sy


def precision(config, tile, d, b, amplitudes, seed, tests, vectors, diagnostics):
    n = tile.dimension
    rng = np.random.default_rng(seed)
    noise = np.random.default_rng(seed + 44139)
    run, gain, sx, sy = factory(config, tile, d, b, amplitudes, rng, vectors)
    errors, truth_power = [], []
    worst_matrix, refinement = 0.0, 0.0
    phase_errors = {1: [], 3: []}
    for m in range(tests):
        w, x = dense_case(seed, m, vectors, n) if diagnostics else operands(rng, vectors, n)
        trial = run(w, x)
        truth = x @ w.T
        target = np.sum(truth**2)
        charge = observe(trial, d, b, noise, 0.0)
        out = np.clip(
            gain * charge + noise.normal(0, d.output_field_error, charge.shape), -d.clip, d.clip
        )
        err = np.sum((out - truth) ** 2) / len(charge)
        errors.append(err)
        truth_power.append(target)
        worst_matrix = max(worst_matrix, sqrt(err / target))
        if diagnostics:
            for phase, phase_sums in phase_errors.items():
                charge = observe(trial, d, b, noise, phase)
                out = np.clip(
                    gain * charge + noise.normal(0, d.output_field_error, charge.shape),
                    -d.clip,
                    d.clip,
                )
                phase_sums.append(np.sum((out - truth) ** 2) / len(charge))
            if m == 0:
                fine = run(w, x[:1], refine=True)
                refinement = float(np.linalg.norm(trial[:1] - fine) / np.linalg.norm(truth[:1]))
    stress_w = np.full((n, n), 1 / sqrt(n))
    stress_x = np.stack((np.ones(n), (-1.0) ** np.arange(n)))
    aligned, null = np.clip(gain * run(stress_w, stress_x).real, -d.clip, d.clip)
    result = dict(
        rms=sqrt(sum(errors) / sum(truth_power)),
        rms_worst=worst_matrix,
        matrix_count=tests,
        vectors_per_matrix=vectors,
        aligned_target=sqrt(n),
        aligned_mean=float(np.mean(aligned)),
        null_absolute_rms=float(np.sqrt(np.mean(null**2))),
        max_gain=float(np.max(gain)),
        min_gain=float(np.min(gain)),
    )
    if diagnostics:
        result.update(
            rms_per_matrix=[sqrt(e / p) for e, p in zip(errors, truth_power)],
            refinement=refinement,
            panel="shared dense_case",
        )
        for phase, sums in phase_errors.items():
            result[f"phase_{phase}deg_rms"] = sqrt(sum(sums) / sum(truth_power))
        # All mathematical answers are inside the writer's range on both
        # probes. Check cancellation and spectral sparsity independently of
        # the calibrated random-matrix ensemble and of saturation at ±3.
        pattern = np.ones(n)
        pattern[: n // 2 - 5] = -1.0
        high_crest_w = sy[:, None] * (sx * pattern / sqrt(n))[None, :]
        raw = run(high_crest_w, sx[None, :]).real
        target = sx[None, :] @ high_crest_w.T
        output = np.clip(gain * raw, -d.clip, d.clip)
        stress_error = float(np.linalg.norm(output - target) / np.linalg.norm(target))
        diagonal = np.diag(rng.choice([-1.0, 1.0], n))
        x = rng.uniform(-sqrt(3), sqrt(3), (vectors, n))
        raw = run(diagonal, x)
        target = x @ diagonal.T
        charge = observe(raw, d, b, noise, 0.0)
        output = np.clip(
            gain * charge + noise.normal(0, d.output_field_error, charge.shape), -d.clip, d.clip
        )
        result.update(
            inrange_crest_target=float(np.max(abs(sx[None, :] @ high_crest_w.T))),
            inrange_crest_deterministic_rms=stress_error,
            signed_diagonal_rms=float(
                np.linalg.norm(output - target) / (sqrt(len(output)) * np.linalg.norm(target))
            ),
        )
    return result


def score(config, seed, tests, vectors, diagnostics):
    sched, tile, d, b, amplitudes = ledger(config)
    n = tile.dimension
    e, rows, group, rate, top, stations = (config[k] for k in SCHEDULE_KEYS)
    copies = n // group
    guides = sched["guides"]
    _, pitch, duration = geometry(e, rows, config.get("data_pitch_ghz", 50.))
    tones = spectral_map(e, rows, n, config.get("projection")=="single")[3]
    count = dict(
        guides=guides,
        return_loops=sched["rings"],
        pump_injection_ports=guides,
        pump_rejection_filters=guides,
        idler_selectors=guides,
        balanced_receivers=guides * rows,
        data_splitters=copies - 1,
        routing_switches=sched["rings"] if top == "ring" else copies - 1,
        input_delay_paths=copies - 1 if top == "straight" else 0,
        hold_cells=sched["holds"],
        output_encoders=n,
        input_encoders=n,
        comb_multiplexers=2,
        reference_distributions=1,
        shared_controls=1,
        calibration_settings=tile.visits if config["calibration"] == "depth" else 1,
    )
    if config.get("projection")=="single":
        count["quadrature_signal_splitters"] = guides * (rows//2)
    rails = dict(
        pump=b.pump,
        output=b.regen,
        initial_input_and_driver=b.initial,
        lo=b.lo,
        receiver_driver_controls=b.electronic,
        extra_routing_and_hold=ROUTE_PJ * 1000 / n**2,
    )
    result = dict(
        architecture=f"{rows}-row SFG {e} {top}",
        regime=f"fresh-native-{config['slope']:g}x",
        universal=True,
        boundary="isolated",
        rate_gvec_s=rate,
        energy_fj_mac=sum(rails.values()),
        guides=guides,
        parts=count,
        feasible=True,
        precision_basis="propagation",
        slope=config["slope"],
        weight_reuse_vectors=1,
        dimension=n,
        data_pitch_ghz=config.get("data_pitch_ghz", 50.),
        pump_teeth=tones,
        pump_pitch_ghz=pitch,
        packet_ps=duration,
        visits=n // rows,
        macs_per_visit=n * rows,
        rms_receiver_target=d.read_rms,
        port_photons=b.port_photons,
        minimum_passive_data_transmission=float(min(amplitudes) ** 2),
        timing=sched,
        rails_fj_mac=rails,
        notes="Fresh native weight light charged at 25% before injection; signed range ±3. "
        "Electronics, routing and storage are budget allocations. Flat phase matching, "
        "phase-stable incidence, ideal idler selection; installed blocks exclude upstream optical weight synthesis.",
    )
    if config.get("projection")=="single":
        result["architecture"] += " with split I/Q idler"
    result.update(precision(config, tile, d, b, amplitudes, seed, tests, vectors, diagnostics))
    result.update(input_headroom=config.get("input_headroom",d.clip),signed_headroom=d.clip)
    return result


def evaluate(config, seed):
    return score(config, seed, tests=2, vectors=4, diagnostics=False)


def validate(config, seed):
    result = score(config, seed, tests=8, vectors=12, diagnostics=True)
    # The isolated source and restored port each disperse a carrier comb
    # before per-tooth encoding, in addition to the two recombining muxes.
    result["parts"]["comb_demultiplexers"] = 2
    return result


def challenge(config, seed):
    """Common structured targets using the same factory gain as validate()."""
    _, tile, d, b, amplitudes = ledger(config)
    run, gain, sx, sy = factory(config, tile, d, b, amplitudes, np.random.default_rng(seed), 12)
    noise = np.random.default_rng(seed + 24121)
    results = {}
    targets = challenge_cases(seed, tile.dimension)
    pattern = np.ones(tile.dimension)
    pattern[:tile.dimension // 2 - 5] = -1
    targets["in_range_code_2596"] = (sy[:, None] * (sx * pattern / sqrt(tile.dimension))[None, :],
                                     sx[None, :])
    for name, (w, x) in targets.items():
        trial = run(w, x)
        target = x @ w.T
        charge = observe(trial, d, b, noise, 0.0)
        emitted = np.clip(
            gain * charge + noise.normal(0, d.output_field_error, charge.shape), -d.clip, d.clip
        )
        error = emitted - target
        metrics = dict(
            relative_rms=float(np.sqrt(np.mean(error**2) / np.mean(target**2))),
            absolute_rms=float(np.sqrt(np.mean(error**2))),
            target_max=float(np.max(abs(target))),
        )
        zero_rows = ~np.any(w, axis=1)
        if zero_rows.any():
            metrics["zero_rows_absolute_rms"] = float(np.sqrt(np.mean(error[..., zero_rows] ** 2)))
        if name == "aligned_and_cancelling":
            metrics["aligned_absolute_rms"] = float(np.sqrt(np.mean(error[:, 0] ** 2)))
            metrics["aligned_mean_magnitude"] = float(np.mean(abs(emitted[:, 0, ~zero_rows])))
            metrics["null_absolute_rms"] = float(np.sqrt(np.mean(error[:, 1] ** 2)))
        results[name] = metrics
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--seed", type=int, default=1296)
    args = ap.parse_args()
    import json

    if args.test:
        verify_solver()
        from coded_multirow import nonlinear

        # Every guide must fit its optical interaction and switch settling
        # time in the scheduled slot. One vector includes all 128 rows.
        for enc, rows, group, rate, top, stations in schedules():
            _, _, dur = geometry(enc, rows)
            schedule = timing(rows, group, stations, top, rate, dur)
            coverage = [
                (g * group + depth * rows + r)
                for g in range(N // group)
                for depth in range(group // rows)
                for r in range(rows)
            ]
            assert coverage == list(range(N))
            assert schedule["slot_ps"] >= dur and schedule["holds"] >= N
            if top == "ring":
                occupied = {
                    (lap * schedule["trip_ps"]) % (1000 / rate) for lap in range(schedule["laps"])
                }
                assert len(occupied) == schedule["laps"]
        for enc in ("iq", "real"):
            conf = dict(
                encoding=enc,
                rows=4,
                group=64,
                rate=1.0,
                topology="ring",
                stations=4,
                slope=4.0,
                read_rms=0.075,
                power_scale=1.0,
                calibration="global",
            )
            _, tile, d, b, amplitudes = ledger(conf)
            varied = dict(conf, power_scale=1.59)
            bb = ledger(varied)[3]
            np.testing.assert_allclose(bb.pump / b.pump, varied["power_scale"])
            np.testing.assert_allclose(bb.port_photons * bb.transfer, b.port_photons * b.transfer)
            rng = np.random.default_rng(124)
            w, x = operands(rng, 2)
            sx = rng.choice([-1.0, 1.0], N)
            sy = rng.choice([-1.0, 1.0], N)
            z = propagate(conf, tile, d, b, amplitudes, w, x, sx, sy)
            fine = propagate(conf, tile, d, b, amplitudes, w, x, sx, sy, True)
            np.testing.assert_allclose(z, fine, rtol=0.001, atol=1e-5)
            if enc == "iq":
                rk = nonlinear(
                    Layout(N, 2, 64),
                    d,
                    b,
                    w * sy[:, None],
                    x,
                    sx,
                    visit_transmission=amplitudes**2,
                    samples=1024,
                )
                np.testing.assert_allclose(z, sy * rk, rtol=1e-6, atol=1e-8)
            print(enc, "full-grid convergence verified")
        print("64/32/16 visit coverage, timing and source-ledger tests passed")
    print(
        json.dumps(
            evaluate(propose(np.random.default_rng(args.seed)), args.seed), ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
