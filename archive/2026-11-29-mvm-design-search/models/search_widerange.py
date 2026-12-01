"""Coarse column-tiled SFG with passive coherent partials and explicit range.

One program assigns distinct blocks of native input teeth to independent guides.
All column lanes target the same idler carriers. Lossless spatial combining pays
1/sqrt(number of column lanes) in field. Optional dynamic data/pump signs use
four contiguous spectral bands and are charged on the optical and driver rails.
"""

import argparse
from dataclasses import replace
from functools import lru_cache
from math import ceil, log2, sqrt

import numpy as np
from scipy.linalg import hadamard

from multirow_energy import Tile, budget, observe, operands
from optimization_workload import challenge_cases, dense_case
from pump_reuse import empty_idler_mix, verify_solver
from search_rows import POWER_SCALES, READ_RMS, geometry, schedules, timing
from sfg_system import COUPLING, Design, N, to_spectrum, to_time


# A component sensitivity for two spectral routers and a phase shifter in a
# four-band mask, 60 fJ per phase setting and 0.1 mW per active mask bank.
MASK_DB, SIGN_DRIVER_FJ, MASK_CONTROL_MW = 1.2, 60.0, 0.1
WIDE = sqrt(3 * N)


def propose(rng, parent=None):
    keys = ("encoding", "rows", "group", "rate", "topology", "stations")

    def draw():
        enc, rows, group, rate, top, stations = schedules()[int(rng.integers(len(schedules())))]
        return dict(zip(keys, (enc, rows, group, rate, top, stations)))

    if parent is None:
        c = draw()
        c.update(
            columns=int(rng.choice((16, 32, 64))),
            slope=float(rng.choice((1.0, 4.0))),
            read_rms=float(rng.choice(READ_RMS)),
            power_scale=float(rng.choice(POWER_SCALES)),
            wide=bool(rng.integers(2)),
            bands=1,
        )
        if c["encoding"] == "real" and rng.random() < 0.5:
            c["bands"] = 4
        return c
    c = dict(parent)
    key = str(
        rng.choice(("schedule", "columns", "slope", "read_rms", "power_scale", "wide", "bands"))
    )
    if key == "schedule":
        target = draw()
        c.update(target)
    if key == "columns":
        c[key] = int(rng.choice((16, 32, 64)))
    if key == "slope":
        c[key] = 5.0 - c[key]
    if key == "read_rms":
        c[key] = float(rng.choice(READ_RMS))
    if key == "power_scale":
        c[key] = float(rng.choice(POWER_SCALES))
    if key == "wide":
        c[key] = not c[key]
    if key == "bands":
        c[key] = 5 - c[key]
    if c["encoding"] == "iq":
        c["bands"] = 1
    return c


def propose_robust(rng, parent=None):
    """Search narrower stripes, power imbalance, and four fixed Walsh replicas."""
    fresh = propose(rng)
    fresh.update(
        columns=int(rng.choice((4, 8, 16, 32, 64))),
        power_scale=float(rng.choice((0.04, 0.08, 0.16, 0.3, 0.5, 0.8, 1.2, 2.0, 3.2))),
        read_rms=float(rng.choice((0.035, 0.045, 0.06, 0.075, 0.09, 0.105))),
        wide=True,
    )
    fresh["replicas"] = 4 if fresh["encoding"] == "real" and rng.random() < 0.55 else 1
    if parent is None:
        c = fresh
    else:
        c = dict(parent)
        key = rng.choice(("schedule", "columns", "power_scale", "read_rms", "replicas", "slope"))
        if key == "schedule":
            c.update(
                {k: fresh[k] for k in ("encoding", "rows", "group", "rate", "topology", "stations")}
            )
        else:
            c[key] = fresh[key]
    if c["encoding"] == "iq":
        c["bands"], c["replicas"] = 1, 1
    if c["replicas"] == 4:
        c["bands"] = 4
    return c


@lru_cache(maxsize=24)
def mapping(e, rows, cols):
    stride, _, _ = geometry(e, rows)
    inputs = np.arange(cols) * stride
    outputs = inputs[-1] + np.arange(rows)
    addr = outputs[:, None] - inputs
    tones = int(outputs[-1]) + 1
    samples = 1 << (2 * (tones + int(inputs[-1])) - 1).bit_length()
    rng = np.random.default_rng(297)
    test = rng.normal(size=(rows, cols))
    p = np.zeros(tones, complex)
    if e == "real":
        p[addr] = test
    else:
        p.real[addr[:stride]] = test[:stride]
        p.imag[addr[stride:]] = test[stride:]
    # The selected physical output transfer is checked for every basis input.
    x = np.zeros((cols, int(inputs[-1]) + 1))
    x[np.arange(cols), inputs] = 1.0
    mat = np.array([np.convolve(p, v)[outputs] for v in x]).T
    if e == "iq":
        mat[stride:] *= -1j
    np.testing.assert_allclose(mat.real, test)
    return inputs, outputs, addr, tones, samples


def ledger(c):
    cols, rows, group = c["columns"], c["rows"], c["group"]
    strips, copies = N // cols, N // group
    if (
        cols not in (4, 8, 16, 32, 64)
        or c["bands"] not in (1, 4)
        or (c["bands"] > 1 and c["encoding"] != "real")
        or c.get("replicas", 1) not in (1, 4)
        or (c.get("replicas", 1) > 1 and c["bands"] != 4)
    ):
        raise ValueError("Unsupported column or modulation layout")
    _, pitch, duration = geometry(c["encoding"], rows)
    sc = timing(rows, group, c["stations"], c["topology"], c["rate"], duration)
    if not sc:
        raise ValueError("Packet collisions in the proposed data schedule")
    tile = Tile(rows, cols, group, pitch)
    visits = np.arange(tile.visits)
    laps = visits // c["stations"] if c["topology"] == "ring" else 0
    power = 10 ** (-0.02 * (visits + laps))
    guides = sc["guides"] * strips
    mask_banks = (strips + guides) if c["bands"] > 1 else 0
    mask_db = MASK_DB if mask_banks else 0.0
    replicas = c.get("replicas", 1)
    replica_split_db = 0.15 * log2(replicas)
    data_db = 0.2 * max(1, ceil(log2(copies))) + 0.15 * log2(strips) + mask_db + replica_split_db
    d = replace(
        Design(),
        slope_ratio=c["slope"],
        read_rms=c["read_rms"] * sqrt(replicas),
        gvectors_per_second=c["rate"],
        clip=WIDE if c["wide"] else 3.0,
        input_transmission=0.85 * 10 ** (-data_db / 10),
        weight_efficiency=0.25 * 10 ** (-(0.2 + mask_db + replica_split_db) / 10),
        collection=0.8 * 10 ** (-0.1 * log2(strips) / 10),
    )
    b = budget(
        tile,
        d,
        isolated=True,
        quadrature_load=2.0 if c["encoding"] == "iq" else 1.0,
        visit_transmission=power,
    )
    a = c["power_scale"]
    b = replace(
        b,
        transfer=b.transfer * a,
        pump=b.pump * a,
        regen=b.regen / a,
        initial=b.initial + b.regen * (1 / a - 1),
        port_photons=b.port_photons / a,
    )
    # Fixed per-vector clock/routing allocation plus actual per-pass mask
    # settings at each pump site. The signed inputs only traverse a mask once.
    mask_fj = (
        (
            int(replicas == 1) * c["bands"] * (strips + strips * (N // rows)) * SIGN_DRIVER_FJ
            + 1000 * mask_banks * MASK_CONTROL_MW / c["rate"]
        )
        if mask_banks
        else 0.0
    )
    extras = (2000.0 + mask_fj) / N**2
    return tile, d, b, np.sqrt(power), sc, extras


def field_mean(z):
    """A 3-D argument carries one independent optical array on its first axis."""
    return z.mean(axis=0) if z.ndim == 3 else z


def measure(z, d, b, rng, phase):
    if z.ndim == 2:
        return observe(z, d, b, rng, phase)
    signal = sqrt(b.signal) * z * np.exp(-1j * np.deg2rad(phase))
    ref = sqrt(b.reference)
    shape = (48, *z.shape[1:])
    plus = np.sum(abs(ref + signal) ** 2 / 2, axis=0)
    minus = np.sum(abs(ref - signal) ** 2 / 2, axis=0)
    delta = rng.poisson(plus, shape) - rng.poisson(minus, shape)
    v = 2 * 1.380649e-23 * 300 * d.reset_cap_ff * 1e-15 / (1.602176634e-19) ** 2
    v += d.receiver_electrons_rms**2
    # One independently reset pair per replica, followed by charge averaging.
    return (delta + rng.normal(0, sqrt(len(z) * v), shape)) / (2 * len(z) * ref * sqrt(b.signal))


def run(c, tile, d, b, a, w, x, signs_x, signs_y, codes, refine=False):
    C, R, B = tile.cols, tile.rows, tile.strips
    inputs, outputs, addr, _, nfft = mapping(c["encoding"], R, C)
    nfft *= 2 if refine else 1
    groups = N // tile.group
    fixed = signs_x.reshape(B, C)
    if c["bands"] > 1:
        pattern = hadamard(c["bands"])[codes][:, np.arange(C) // (C // c["bands"])]
        sx = fixed[None, :, :] * pattern[:, None, :]
    else:
        sx = np.broadcast_to(fixed, (len(x), B, C))
    weight = (w * signs_y[:, None]).reshape(groups, tile.visits, R, B, C).transpose(0, 1, 3, 2, 4)
    spec = np.zeros((B, len(x), nfft), complex)
    scale = sqrt(B * b.signal / (d.collection * b.transfer))
    spec[..., inputs] = scale * (sx * x.reshape(len(x), B, C)).transpose(1, 0, 2)
    data = np.broadcast_to(to_time(spec, nfft), (groups, *spec.shape))
    z = np.zeros((len(x), groups, tile.visits, R), complex)
    coupling = COUPLING * sqrt(d.slope_ratio)
    half = R // 2
    for v in range(tile.visits):
        # Per-vector pump is already optically supplied with the fixed port
        # coding. On real-address banks the four-band mask flips contiguous
        # runs of R pump teeth to match the chosen data-column group.
        vals = weight[:, v, :, None, :, :] * sx.transpose(1, 0, 2)[None, :, :, None, :]
        pump = np.zeros((groups, B, len(x), nfft), complex)
        if c["encoding"] == "real":
            pump[..., addr] = vals
        else:
            pump.real[..., addr[:half]] = vals[..., :half, :]
            pump.imag[..., addr[half:]] = vals[..., half:, :]
        p = to_time(pump, nfft) * (sqrt(b.transfer) / (a[v] * coupling))
        data, _, idler = empty_idler_mix(data, p, coupling)
        partial = to_spectrum(idler)[..., outputs].sum(axis=1)
        if c["encoding"] == "iq":
            partial[..., half:] *= -1j
        z[:, :, v] = partial.transpose(1, 0, 2)
        if v + 1 < tile.visits:
            data *= a[v + 1] / a[v]
    return z.reshape(len(x), N) * signs_y / (scale * sqrt(b.transfer))


def optics(c, seed, vectors):
    tile, d, b, a, sc, extras = ledger(c)
    fixed = np.random.default_rng(2596)
    sx = fixed.choice([-1.0, 1.0], N)
    sy = fixed.choice([-1.0, 1.0], N)
    rr = np.random.default_rng(seed + 577)

    def propagate(w, x, which=None, refine=False):
        if c.get("replicas", 1) == 4:
            return np.stack(
                [run(c, tile, d, b, a, w, x, sx, sy, np.full(len(x), k), refine) for k in range(4)]
            )
        codes = rr.integers(c["bands"], size=len(x)) if which is None else which
        return run(c, tile, d, b, a, w, x, sx, sy, codes, refine)

    factory = np.random.default_rng(seed + 11497)
    w, x = operands(factory, 2 * vectors)
    raw = field_mean(propagate(w, x)).real
    truth = x @ w.T
    shape = (len(x), N // tile.group, tile.visits, tile.rows)
    gain = np.sum((raw * truth).reshape(shape), axis=(0, 1, 3)) / np.sum(
        (raw**2).reshape(shape), axis=(0, 1, 3)
    )
    gain = np.tile(np.repeat(gain, tile.rows), N // tile.group)
    return tile, d, b, sc, extras, sx, sy, propagate, gain


def score(c, seed, valid):
    vectors, trials = (12, 8) if valid else (4, 2)
    tile, d, b, sc, extra, sx, sy, propagate, gain = optics(c, seed, vectors)
    noise = np.random.default_rng(seed + 21197)
    phases = (0, 1, 3) if valid else (0,)
    replicas = c.get("replicas", 1)
    errors = {p: [] for p in phases}
    targets = []
    refinement = None
    rng = np.random.default_rng(seed + 6548)
    for i in range(trials):
        w, x = dense_case(seed, i, vectors) if valid else operands(rng, vectors)
        codes = rng.integers(c["bands"], size=len(x))
        raw = propagate(w, x, codes)
        target = x @ w.T
        targets.append(float(np.sum(target**2)))
        if valid and i == 0:
            fine = propagate(w, x[:1], codes[:1], True)
            refinement = float(
                np.linalg.norm(field_mean(fine) - field_mean(raw)[:1]) / np.linalg.norm(target[:1])
            )
        for p in phases:
            charge = measure(raw, d, b, noise, p)
            out = np.clip(
                gain * charge + noise.normal(0, d.output_field_error, charge.shape), -d.clip, d.clip
            )
            errors[p].append(float(np.sum((out - target) ** 2) / len(out)))
    per = [sqrt(e / t) for e, t in zip(errors[0], targets)]
    repeated = np.full((N, N), 1 / sqrt(N))
    stressx = np.stack((np.ones(N), (-1.0) ** np.arange(N), np.ones(N) * sqrt(3)))
    unit_align, null, extreme = np.clip(
        gain * field_mean(propagate(repeated, stressx)).real, -d.clip, d.clip
    )
    # Every possible random Walsh code sees exactly this SAME signed matrix
    # and input; the worst code reveals that the scheme is probabilistic.
    p = np.ones(N)
    p[: N // 2 - 5] = -1.0
    hard_w = sy[:, None] * (sx * p / sqrt(N))[None, :]
    codes = np.arange(c["bands"] if replicas == 1 else 1)
    crest_x = np.tile(sx, (len(codes), 1))
    target = crest_x @ hard_w.T
    crest_raw = propagate(hard_w, crest_x, codes)
    crest = np.clip(gain * field_mean(crest_raw).real, -d.clip, d.clip)
    code_error = np.linalg.norm(crest - target, axis=1) / np.linalg.norm(target, axis=1)
    crest_charge = measure(crest_raw, d, b, noise, 0.0)
    crest_read = np.clip(
        gain * crest_charge + noise.normal(0, d.output_field_error, crest_charge.shape),
        -d.clip,
        d.clip,
    )
    crest_read_error = np.sqrt(
        np.mean((crest_read - target) ** 2, axis=(0, 2)) / np.mean(target**2, axis=1)
    )
    B = tile.strips
    sites = sc["guides"]
    guides = B * sites
    copies = N // tile.group
    parts = dict(
        guides=guides,
        return_loops=B * sc["rings"],
        pump_injection_ports=guides,
        pump_rejection_filters=guides,
        comb_demultiplexers=2,
        comb_multiplexers=2,
        column_interleavers=1,
        partial_combiners=sites * (B - 1),
        idler_selectors=sites,
        balanced_receivers=sites * tile.rows,
        input_encoders=N,
        output_encoders=N,
        hold_cells=sc["holds"],
        shared_controls=1,
        reference_distributions=1,
        calibration_settings=tile.visits,
        data_splitters=B * (copies - 1),
        routing_switches=B * (sc["rings"] if c["topology"] == "ring" else copies - 1),
        input_delay_paths=B * (copies - 1) if c["topology"] == "straight" else 0,
    )
    if c["bands"] > 1:
        parts.update(
            mask_wavelength_routers=2 * (guides + B), sign_shifters=c["bands"] * (guides + B)
        )
    shared = {
        "comb_demultiplexers",
        "comb_multiplexers",
        "input_encoders",
        "output_encoders",
        "shared_controls",
        "column_interleavers",
    }
    parts = {k: v if k in shared else v * replicas for k, v in parts.items()}
    if replicas > 1:
        parts.update(
            replica_data_splitters=(replicas - 1) * B,
            replica_pump_splitters=(replicas - 1) * guides,
            analog_sum_channels=sites * tile.rows,
            analog_sum_inputs=replicas * sites * tile.rows,
        )
    _, pitch, duration = geometry(c["encoding"], tile.rows)
    tones = mapping(c["encoding"], tile.rows, tile.cols)[3]
    rails = dict(
        pump=replicas * b.pump,
        output=replicas * b.regen,
        lo=replicas * b.lo,
        initial=replicas * b.regen + d.driver_fj_per_row / N,
        readout_drive_control=b.electronic + (replicas - 1) * d.receiver_fj_per_row / N,
        route_hold_and_signs=replicas * extra + (replicas - 1) * SIGN_DRIVER_FJ / N,
    )
    # Route/hold includes a 60 fJ per additional balanced-channel sample
    # provision for analog summation. Initial and final transmitters are shared;
    # each emits the brightness required by M-way optical fanout on the interface.
    result = dict(
        architecture=f"{tile.rows}x{tile.cols} column-tiled {c['encoding']} SFG {c['topology']}"
        + (f" {replicas}-array static Walsh sum" if replicas > 1 else ""),
        regime=f"fresh-native-{c['slope']:g}x",
        universal=True,
        boundary="isolated",
        rate_gvec_s=c["rate"],
        energy_fj_mac=sum(rails.values()),
        rms=sqrt(sum(errors[0]) / sum(targets)),
        guides=guides * replicas,
        parts=parts,
        feasible=True,
        precision_basis="propagation",
        signed_headroom=d.clip,
        slope=c["slope"],
        weight_reuse_vectors=1,
        pump_teeth=tones,
        pump_pitch_ghz=pitch,
        packet_ps=duration,
        pump_span_per_guide_thz=(tones - 1) * pitch / 1000,
        pump_family_span_thz=((tones - 1) * pitch + (N - tile.cols) * 50) / 1000,
        visits=replicas * N**2 // (tile.rows * tile.cols),
        macs_per_visit=tile.rows * tile.cols,
        rms_worst=max(per),
        matrix_count=trials,
        vectors_per_matrix=vectors,
        port_photons=replicas * b.port_photons,
        replicas=replicas,
        aligned_target=sqrt(N),
        aligned_mean=float(unit_align.mean()),
        null_absolute_rms=float(np.sqrt(np.mean(null**2))),
        full_range_positive_target=WIDE,
        full_range_positive_mean=float(extreme.mean()),
        full_range_positive_relative_error=float(np.sqrt(np.mean((extreme - WIDE) ** 2)) / WIDE),
        inrange_crest_target=10 / sqrt(N),
        inrange_crest_deterministic_rms=float(np.sqrt(np.mean(code_error**2))),
        inrange_crest_worst_code_rms=float(max(code_error)),
        rms_per_matrix=per,
        inrange_crest_regenerated_rms=float(np.sqrt(np.mean(crest_read_error**2))),
        inrange_crest_worst_code_regenerated_rms=float(max(crest_read_error)),
        rails_fj_mac=rails,
        timing=sc,
        notes="Fresh optically supplied weights. Full data/weight depletion and coherent partial fan-in. "
        "Factory depth gains and bounded unit-row dense ensemble. Optional four-band signs add 1.2 dB per mask, "
        "60 fJ per setting and 0.1 mW per mask site. Broad phase matching and ideal idler selection assumed.",
    )
    if valid:
        hifine = field_mean(propagate(hard_w, crest_x, codes, True))
        # Use absolute RMS in the null lane. Refinement is an optical check
        # before receiver sampling and before writer saturation.
        stress_codes = np.zeros(len(stressx), dtype=int)
        low = field_mean(propagate(repeated, stressx, stress_codes))
        high = field_mean(propagate(repeated, stressx, stress_codes, True))
        result.update(
            refinement=refinement,
            crest_refinement=float(
                np.linalg.norm(hifine - field_mean(crest_raw)) / np.linalg.norm(target)
            ),
            positive_fullscale_refinement=float(
                np.linalg.norm(high[-1] - low[-1]) / (sqrt(N) * WIDE)
            ),
            null_absolute_refinement=float(np.linalg.norm(high[1] - low[1]) / sqrt(N)),
            phase_1deg_rms=sqrt(sum(errors[1]) / sum(targets)),
            phase_3deg_rms=sqrt(sum(errors[3]) / sum(targets)),
            panel="shared dense_case",
        )
    return result


def evaluate(config, seed):
    return score(config, seed, False)


def validate(config, seed):
    return score(config, seed, True)


def challenge(config, seed):
    tile, d, b, sc, extra, sx, sy, run, gain = optics(config, seed, 12)
    noise = np.random.default_rng(seed + 7806)
    results = {}
    for name, (w, x) in challenge_cases(seed).items():
        raw = run(w, x)
        target = x @ w.T
        charge = measure(raw, d, b, noise, 0.0)
        out = np.clip(
            gain * charge + noise.normal(0, d.output_field_error, charge.shape), -d.clip, d.clip
        )
        err = out - target
        met = dict(
            relative_rms=float(np.sqrt(np.mean(err**2) / np.mean(target**2))),
            absolute_rms=float(np.sqrt(np.mean(err**2))),
            target_max=float(np.max(abs(target))),
        )
        zeros = ~np.any(w, axis=1)
        if zeros.any():
            met["zero_rows_absolute_rms"] = float(np.sqrt(np.mean(err[..., zeros] ** 2)))
        if name == "aligned_and_cancelling":
            met["aligned_absolute_rms"] = float(np.sqrt(np.mean(err[:, 0] ** 2)))
            met["null_absolute_rms"] = float(np.sqrt(np.mean(err[:, 1] ** 2)))
        results[name] = met
    return results


if __name__ == "__main__":
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--optimize", type=int, default=0, metavar="TRIALS")
    parser.add_argument(
        "--robust",
        action="store_true",
        help="Search 4-64 column stripes and replicated static codes.",
    )
    parser.add_argument("--seed", type=int, default=1031)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    if args.test:
        verify_solver()
        for cols, enc, rows, bands in [
            (4, "real", 4, 4),
            (8, "iq", 2, 1),
            (16, "real", 2, 4),
            (32, "real", 4, 1),
            (64, "iq", 8, 1),
        ]:
            c = dict(
                encoding=enc,
                rows=rows,
                group=64,
                rate=1.0,
                topology="straight",
                stations=64 // rows,
                columns=cols,
                slope=4.0,
                read_rms=0.075,
                power_scale=1.0,
                wide=True,
                bands=bands,
            )
            tile, d, b, a, _, _ = ledger(c)
            sx, sy = rng.choice([-1.0, 1.0], size=(2, N))
            w, x = operands(rng, 4)
            codes = np.arange(len(x)) % bands
            weak = replace(b, transfer=b.transfer * 1e-7, signal=b.signal * 1e-14)
            field = run(c, tile, d, weak, a, w, x, sx, sy, codes)
            np.testing.assert_allclose(field.real, x @ w.T, atol=2e-6, rtol=1e-5)
            actual = run(c, tile, d, b, a, w, x, sx, sy, codes)
            fine = run(c, tile, d, b, a, w, x, sx, sy, codes, True)
            assert np.linalg.norm(actual - fine) / np.linalg.norm(x @ w.T) < 0.001
        # Four analog-summed receivers cancel signal differences in their mean;
        # their shot variance retains the full, possibly unequal signal loads.
        c.update(encoding="real", rows=4, columns=8, bands=4, replicas=4, stations=16)
        _, d, b, _, _, _ = ledger(c)
        signals = np.broadcast_to(np.array([1.3, -0.8, 0.8, 1.1])[:, None, None], (4, 8, N))
        reads = measure(signals, d, b, rng, 0.0)
        sigma2 = (
            2 * 1.380649e-23 * 300 * d.reset_cap_ff * 1e-15 / (1.602176634e-19) ** 2
            + d.receiver_electrons_rms**2
        )
        expected_var = (b.reference + b.signal * np.mean(signals**2) + sigma2) / (
            4 * len(signals) * b.reference * b.signal
        )
        assert abs(np.mean(reads) - np.mean(signals)) < 5 * sqrt(expected_var / reads.size)
        assert abs(np.var(reads) / expected_var - 1) < 0.04
        print(
            "Checked five column widths, both encodings, all four dynamic codes, weak-field dense reconstruction, "
            "nonlinearly broadened spectra, four-receiver averaging mean/variance and exact solver."
        )
    if args.optimize:
        if not args.output:
            parser.error("Supply a new JSONL output path for the search audit.")
        # Each category retains a measured nondominated set in energy,
        # worst challenge error, and number of fabricated nonlinear guides.
        fronts = {}
        visited = set()
        with args.output.open("x") as log:
            for trial in range(args.optimize):
                parent = None
                if fronts and rng.random() < 0.68:
                    pool = list(fronts.values())[int(rng.integers(len(fronts)))]
                    parent = pool[int(rng.integers(len(pool)))][0]
                for attempt in range(12):
                    c = (propose_robust if args.robust else propose)(rng, parent)
                    key = json.dumps(c, sort_keys=True)
                    if key not in visited:
                        break
                visited.add(key)
                r = evaluate(c, args.seed + 658)
                worst = max(
                    r["rms"],
                    r["full_range_positive_relative_error"],
                    r["inrange_crest_worst_code_regenerated_rms"],
                    r["null_absolute_rms"],
                )
                coord = np.array((r["energy_fj_mac"], worst, r["guides"]))
                class_key = (c["wide"], c["slope"], c["rate"])
                pool = fronts.setdefault(class_key, [])
                if not any(np.all(f <= coord) for _, f in pool):
                    pool[:] = [(p, f) for p, f in pool if not np.all(coord <= f)]
                    pool.append((c, coord))
                log.write(
                    json.dumps(
                        dict(trial=trial, config=c, result=r, challenge_max=worst), allow_nan=False
                    )
                    + "\n"
                )
        print(
            f"Ran {args.optimize} propagated configurations across {len(fronts)} hardware/range/slot-rate groups."
        )
    elif not args.test:
        c = propose(rng)
        print(json.dumps(dict(config=c, result=evaluate(c, args.seed)), ensure_ascii=False))
