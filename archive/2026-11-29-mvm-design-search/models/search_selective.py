"""Uniform quasi-phase-matched SFG row tiles with finite idler walk-off.

Signal and pump group velocities match. The idler walks through a finite burst,
continuously changing the conversion and back-action inside the guide. All FFT
modes enter the integration, including the sinc passband sidelobes. A fixed
temporal projection reads each selected mode. This is a component sensitivity model.
"""

from dataclasses import replace
from functools import lru_cache
from math import ceil, sqrt

import numpy as np
from scipy import fft

from multirow_energy import budget, observe, operands
from optimization_workload import dense_case, challenge_cases
from pump_reuse import empty_idler_mix
from search_rows import SCHEDULE_KEYS, geometry, ledger as row_ledger, spectral_map, timing
from sfg_system import COUPLING, N


@lru_cache(maxsize=64)
def grid(encoding, rows, walk, refine=False, projection="multiple"):
    inputs, outputs, addrs, _, n = spectral_map(encoding, rows)
    if projection == "single":
        if encoding != "iq" or rows != 2:
            raise ValueError("A single complex idler encodes two real rows.")
        outputs = outputs[:1]
        addrs = np.repeat(outputs[:, None] - inputs, 2, axis=0)
    # After centering the carriers, the original zero-padding convention covers
    # the complete narrow-band input/weight products including sidebands.
    n = max(512, n // 2) * (2 ** int(refine))
    if walk < 0 or walk > 1:
        raise ValueError("Use a positive idler slip of at most one comb period.")
    guard = ceil(n * walk)
    cycles = 4 if walk > 0.49 else 2
    center = int(np.floor(np.mean(outputs)))
    output_bins = outputs - center
    input_center = int(inputs[len(inputs) // 2])
    pump_center = center - input_center
    offsets = output_bins - np.mean(output_bins)
    response = np.sinc(walk * offsets) * np.exp(-1j * np.pi * walk * offsets)
    if np.min(abs(response)) < 0.12:
        raise ValueError("An accepted output lies too near a conversion zero.")
    return inputs - input_center, output_bins, addrs - pump_center, n, cycles, guard, response


def ledger(c):
    enc, rows, group, rate, top, stations = (c[k] for k in SCHEDULE_KEYS)
    projection = c.get("projection", "multiple")
    _, outputs, _, _, _, _, resp = grid(enc, rows, c["walk"], projection=projection)
    read = c.get("aperture", "full")
    if read not in ("full", "dual", "extended"):
        raise ValueError("Unsupported source and receiver aperture.")
    # Two complete emitted periods have a known energy for every coherent
    # weight program. A one-period emitter uses the entire exiting idler.
    duty = 2.0 if read == "extended" else 1.0
    # The Fourier measurement vectors on 2T are orthogonal. On [0,(1+u)T]
    # they have Gram G. Dividing every vector by sqrt(lambda_max(G)) gives
    # a passive contraction with orthogonal output ports and vacuum ancillas.
    delta = outputs[:, None] - outputs
    length = 1 + c["walk"]
    gram = length * np.sinc(length * delta) * np.exp(1j * np.pi * length * delta)
    loss = (
        1.0
        if read == "extended"
        else (2.0 if read == "full" else float(np.linalg.eigvalsh(gram)[-1]))
    )
    if projection == "single":
        loss *= 2  # Simultaneously read conjugate quadratures with a 50:50 optical splitter.
    slot = (duty + c["walk"]) if read == "extended" else (2.0 if read == "full" else length)
    peak = c["slope"] * c["peak_fraction"]
    slope = peak * np.min(abs(resp)) ** 2
    _, tile, base, _, powers = row_ledger(dict(c, slope=slope))
    _, _, period = geometry(enc, rows)
    sc = timing(rows, group, stations, top, rate, period * slot)
    if sc is None:
        raise ValueError("Extended burst overlaps a routing slot.")
    d = replace(
        base,
        clip=sqrt(3 * N) if c["wide"] else 3.0,
        weight_efficiency=base.weight_efficiency / duty,
        laser_efficiency=base.laser_efficiency / duty,
        collection=base.collection / loss,
    )
    b = budget(
        tile,
        d,
        isolated=True,
        quadrature_load=2.0 if enc == "iq" else 1.0,
        visit_transmission=powers**2,
    )
    factor = c["power_scale"]
    b = replace(
        b,
        transfer=b.transfer * factor,
        pump=b.pump * factor,
        regen=b.regen / factor,
        initial=b.initial + b.regen * (1 / factor - 1),
        port_photons=b.port_photons * duty / factor,
    )
    return sc, tile, d, b, powers, duty, peak, float(slope)


@lru_cache(maxsize=64)
def propagators(n, cycles, walk, outcenter, steps):
    # t spans cycles comb periods; the FFT is in cycles per comb period.
    t = -2j * np.pi * walk * (fft.fftfreq(n * cycles, 1 / n) - outcenter) / steps
    e = np.exp(t)
    f1 = np.ones_like(t)
    f2 = np.full_like(t, 0.5)
    nz = abs(t) > 1e-8
    f1[nz] = np.expm1(t[nz]) / t[nz]
    f2[nz] = (np.expm1(t[nz]) - t[nz]) / t[nz] ** 2
    return e, f1, f2


def mix(data, pump, k, props, steps, iterations=2):
    """Exponential midpoint iteration retaining the exact linear idler slip.

    For constant drive F=k*A*P in a slice, C_out=exp(t) C_in + dz phi1(t) F
    and its z average is phi1(t) C_in + dz phi2(t) F. Midpoint estimates of
    data and pump close the depleted three-wave equations. Doubling checks
    spatial and temporal convergence independently of the weak-field formula.
    """
    dz = 1.0 / steps
    e, f1, f2 = props
    c = np.zeros_like(data, dtype=complex)
    for _ in range(steps):
        am, pm = data, pump
        old_average = f1 * c
        for _ in range(iterations):
            drive = fft.fft(k * am * pm, axis=-1)
            cm = fft.ifft(old_average + dz * f2 * drive, axis=-1)
            da, dp = -k * pm.conj() * cm, -k * am.conj() * cm
            am, pm = data + 0.5 * dz * da, pump + 0.5 * dz * dp
        drive = fft.fft(k * am * pm, axis=-1)
        cm = fft.ifft(old_average + dz * f2 * drive, axis=-1)
        data, pump = data - dz * k * pm.conj() * cm, pump - dz * k * am.conj() * cm
        c = e * c + dz * f1 * drive
    return data, pump, fft.ifft(c, axis=-1)


def burst(spectrum, cycles, guard):
    periodic = fft.ifft(spectrum, axis=-1) * spectrum.shape[-1]
    z = np.zeros((*periodic.shape[:-1], cycles * periodic.shape[-1]), complex)
    z[..., : periodic.shape[-1]] = periodic
    z[..., periodic.shape[-1] : periodic.shape[-1] + guard] = periodic[..., :guard]
    return z


def propagate(c, params, w, x, sx, sy, refine=False, diagnostics=False):
    sc, tile, d, b, powers, duty, peak, slope = params
    inputs, outputs, addr, n, cycles, guard, resp = grid(
        c["encoding"], tile.rows, c["walk"], refine, c.get("projection", "multiple")
    )
    steps = c.get("steps", 4) * (2 ** int(refine))
    props = propagators(n, cycles, c["walk"], float(np.mean(outputs)), steps)
    groups = N // tile.group
    scale = sqrt(b.signal / (d.collection * b.transfer))
    sp = np.zeros((len(x), n), complex)
    sp[:, inputs % n] = scale * sx * x
    read = c.get("aperture", "full")
    source_guard = n if read == "extended" else 0
    if read == "extended" and cycles == 2:
        cycles = 4
        props = propagators(n, cycles, c["walk"], float(np.mean(outputs)), steps)
    data = np.broadcast_to(burst(sp, cycles, source_guard), (groups, len(x), cycles * n))
    weights = (w * sy[:, None] * sx).reshape(groups, tile.visits, tile.rows, N)
    original = data
    sumloss = 0.0
    k = COUPLING * sqrt(peak)
    # All accepted outputs share the weaker edge conversion. Alignment and
    # fixed passive attenuation in the sorter remove their known phase/ripple.
    undo = min(abs(resp)) / resp
    if read == "extended":
        undo = undo * np.exp(-2j * np.pi * outputs * guard / n)
    answers = np.empty((len(x), groups, tile.visits, tile.rows), complex)
    for v in range(tile.visits):
        p = np.zeros((groups, n), complex)
        if c["encoding"] == "iq":
            h = tile.rows // 2
            p.real[:, addr[:h] % n] = weights[:, v, :h]
            p.imag[:, addr[h:] % n] = weights[:, v, h:]
        else:
            p[:, addr % n] = weights[:, v]
        pump = (
            burst(p, cycles, source_guard)[:, None, :]
            * sqrt(b.transfer)
            / (COUPLING * sqrt(slope) * powers[v])
        )
        if c.get("flat_exact"):
            data, newpump, idler = empty_idler_mix(data, pump, k)
        else:
            data, newpump, idler = mix(data, pump, k, props, steps)
        if diagnostics:
            inv = np.sum(abs(data) ** 2 + abs(idler) ** 2 - abs(original) ** 2, axis=-1)
            denom = np.sum(abs(original) ** 2, axis=-1)
            p_inv = np.sum(abs(newpump) ** 2 + abs(idler) ** 2 - abs(pump) ** 2, axis=-1)
            p_denom = np.sum(abs(pump) ** 2, axis=-1)
            sumloss = max(
                sumloss,
                float(np.max(abs(inv) / np.maximum(denom, 1))),
                float(np.max(abs(p_inv) / np.maximum(p_denom, 1))),
            )
        if read == "extended":
            keep = fft.fft(idler[..., guard : guard + n], axis=-1)[..., outputs % n] / n
        else:
            # Integral in units of one comb period; collection in the ledger
            # applies the chosen realizable joint mode normalization.
            keep = fft.fft(idler, axis=-1)[..., (cycles * outputs) % (cycles * n)] / n
        keep *= undo
        if c.get("projection") == "single":
            keep = np.concatenate([keep, -1j * keep], axis=-1)
        elif c["encoding"] == "iq":
            keep[..., tile.rows // 2 :] *= -1j
        answers[:, :, v] = keep.swapaxes(0, 1)
        if v + 1 < tile.visits:
            data = data * (powers[v + 1] / powers[v])
            original = data
    z = sy * answers.reshape(len(x), N) / (scale * sqrt(b.transfer))
    return (z, sumloss) if diagnostics else z


def factory(c, seed, nvec, par=None):
    if par is None:
        par = ledger(c)
    rng = np.random.default_rng(seed + 37)
    fixed = np.random.default_rng(2596)
    sx, sy = fixed.choice([-1.0, 1.0], size=(2, N))

    def run(w, x, refine=False):
        return propagate(c, par, w, x, sx, sy, refine)

    w, x = operands(rng, nvec)
    z = run(w, x).real
    shape = (len(x), N // c["group"], c["group"] // c["rows"], c["rows"])
    truth = x @ w.T
    if c.get("calibration", "depth") == "global":
        gain = np.sum(truth * z) / np.sum(z**2)
    else:
        gain = np.sum((truth * z).reshape(shape), axis=(0, 1, 3)) / np.sum(
            z.reshape(shape) ** 2, axis=(0, 1, 3)
        )
        gain = np.tile(np.repeat(gain, c["rows"]), N // c["group"])
    return par, run, gain, sx, sy


def matched_flat(c, par, seed):
    """Same pump and signal at every facet, same LO photons, flat QPM control."""
    sc, tile, d, b, powers, duty, peak, slope = par
    single = c.get("projection") == "single"
    # A matched-velocity idler fits exactly the launched period(s). Two equal
    # periods give twice the useful integrated signal at the same intensity.
    collection = 0.8 * duty / (2 if single else 1)
    transfer = b.transfer * peak / slope
    signal = b.signal * (collection / d.collection) * (transfer / b.transfer)
    d0 = replace(d, collection=collection, slope_ratio=peak)
    b0 = replace(b, signal=signal, transfer=transfer)
    config = dict(c, flat_exact=True, walk=0.0, aperture="extended" if duty == 2 else "dual")
    args = (sc, tile, d0, b0, powers, duty, peak, peak)
    _, run, gain, sx, sy = factory(config, seed, 8, par=args)
    n = np.random.default_rng(seed + 59571)

    def read(w, x, refine=False):
        z = observe(run(w, x, refine), d0, b0, n, 0)
        return np.clip(gain * z + n.normal(0.0, d0.output_field_error, z.shape), -d0.clip, d0.clip)

    num = den = 0.0
    for i in range(8):
        w, x = dense_case(seed, i, 12)
        truth = x @ w.T
        num += np.mean((read(w, x) - truth) ** 2)
        den += np.mean(truth**2)
    pat = np.ones(N)
    pat[: N // 2 - 5] = -1.0
    w = sy[:, None] * (sx * pat / sqrt(N))[None, :]
    x = sx[None, :]
    truth = x @ w.T
    crest = np.sqrt(np.mean((read(w, x, True) - truth) ** 2) / np.mean(truth**2))
    wp = np.full((N, N), 1 / sqrt(N))
    xp = np.stack((np.full(N, sqrt(3)), (-1.0) ** np.arange(N)))
    zp = read(wp, xp, True)
    return dict(
        dense_rms=float(np.sqrt(num / den)),
        inrange_crest_regenerated_rms=float(crest),
        fullscale_positive_rms=float(np.sqrt(np.mean((zp[:, 0] - sqrt(3 * N)) ** 2) / (3 * N))),
        null_absolute_rms=float(np.sqrt(np.mean(zp[:, 1] ** 2))),
        accepted_signal_photons_per_unit=b0.signal,
        reference_photons=b0.reference,
        signal_amplitude_per_tooth=sqrt(signal / (collection * transfer)),
        pump_amplitude_per_unit=sqrt(transfer) / (COUPLING * sqrt(peak)),
    )


def score(c, seed, valid=False):
    par, run, gain, sx, sy = factory(c, seed, 8 if valid else 3)
    sc, tile, d, b, powers, duty, peak, slope = par
    rng = np.random.default_rng(seed + 59571)

    def read(z, angle=0.0):
        a = observe(z, d, b, rng, angle)
        return np.clip(gain * a + rng.normal(0.0, d.output_field_error, a.shape), -d.clip, d.clip)

    def relative(x, y):
        return float(np.sqrt(np.mean((x - y) ** 2) / np.mean(y**2)))

    real_energy, phase_energy, y_energy, per = [], [], [], []
    groups, nv = (8, 12) if valid else (2, 3)
    refine_error = None
    for i in range(groups):
        w, x = dense_case(seed, i, nv)
        z = run(w, x)
        truth = x @ w.T
        y_energy.append(np.mean(truth**2))
        output = read(z)
        real_energy.append(np.mean((output - truth) ** 2))
        per.append(relative(output, truth))
        if valid:
            phase_energy.append(np.mean((read(z, 3) - truth) ** 2))
            if i == 0:
                finer = run(w, x[:1], True)
                refine_error = float(np.linalg.norm(finer - z[:1]) / np.linalg.norm(truth[:1]))
    hard = np.ones(N)
    hard[: N // 2 - 5] = -1
    w = sy[:, None] * (sx * hard / sqrt(N))[None, :]
    x = sx[None, :]
    ch = rng.choice([-1.0, 1.0], size=(3, N))
    z = run(w, x)
    hard_truth = x @ w.T
    hard_refine = None
    invariants = None
    crest_convergence = []
    if valid:
        for level in (1, 2, 3):
            finer, invariants = propagate(c, par, w, x, sx, sy, level, True)
            change = float(np.linalg.norm(finer - z) / np.linalg.norm(hard_truth))
            crest_convergence.append(change)
            z = finer
            if level >= 2 and change < 0.003:
                break
        hard_refine = crest_convergence[-1]
    crest = relative(read(z), hard_truth)
    det = relative(np.clip(gain * z.real, -d.clip, d.clip), hard_truth)
    wp = np.full((N, N), 1 / sqrt(N))
    xp = np.stack((np.ones(N), (-1.0) ** np.arange(N), np.full(N, sqrt(3))))
    zx = run(wp, xp, 1 if valid else 0)
    out = read(zx)
    target = xp @ wp.T
    n = N
    R = c["rows"]
    _, pitch, period = geometry(c["encoding"], R)
    single = c.get("projection") == "single"
    teeth = N if single else spectral_map(c["encoding"], R)[3]
    copies = n // c["group"]
    rails = dict(
        pump=b.pump,
        initial=b.initial,
        regen=b.regen,
        lo=b.lo,
        electronics=b.electronic,
        routing_and_hold=2000 / n**2,
    )
    parts = dict(
        guides=sc["guides"],
        return_loops=sc["rings"],
        pump_injection_ports=sc["guides"],
        pump_rejection_filters=sc["guides"],
        comb_multiplexers=2,
        comb_demultiplexers=2,
        balanced_receivers=sc["guides"] * R,
        input_encoders=n,
        output_encoders=n,
        hold_cells=sc["holds"],
        reference_distributions=1,
        shared_controls=1,
        calibration_settings=1 if c.get("calibration") == "global" else tile.visits,
        fixed_output_equalizers=sc["guides"] * R,
        data_splitters=copies - 1,
        idler_selectors=sc["guides"],
        routing_switches=sc["rings"] if c["topology"] == "ring" else copies - 1,
        input_delay_paths=copies - 1 if c["topology"] == "straight" else 0,
    )
    read_mode = c.get("aperture", "full")
    if single:
        parts["quadrature_splitters"] = sc["guides"]
        parts["fixed_output_equalizers"] = 0
    if read_mode == "dual" and not single:
        # A generic passive dilation and its temporal-mode interface are still
        # a component hypothesis. Count R field-mode conversion ports per site
        # plus a conservative dense 2R lossless mesh implementation per site.
        parts.update(
            temporal_mode_ports=R * sc["guides"],
            temporal_mode_mesh_couplers=sc["guides"] * R * (2 * R - 1),
        )
    result = dict(
        architecture=f"{R}-row uniform-QPM selective {c['encoding']} SFG {c['topology']} {read_mode} window"
        + (" one complex idler" if single else ""),
        regime=f"fresh-native-{c['slope']:g}x peak, {c['peak_fraction']:g} relative QPM peak",
        universal=True,
        boundary="isolated",
        rate_gvec_s=c["rate"],
        feasible=True,
        precision_basis="propagation",
        slope=c["slope"],
        guide_peak_ratio=peak,
        effective_weakest_pump_slope_ratio=slope,
        pump_teeth=teeth,
        pump_pitch_ghz=pitch,
        pump_span_thz=(teeth - 1) * pitch / 1000,
        packet_ps=period * duty,
        orthogonal_period_ps=period,
        idler_slip_ps=period * c["walk"],
        collected_idler_span_ps=(
            2 * period
            if read_mode == "full"
            else (1 + c["walk"]) * period
            if read_mode == "dual"
            else period
        ),
        power_collection_fraction=d.collection / 0.8,
        source_duty=duty,
        visits=N // R,
        macs_per_visit=N * R,
        weight_reuse_vectors=1,
        guides=sc["guides"],
        parts=parts,
        energy_fj_mac=sum(rails.values()),
        rails_fj_mac=rails,
        rms=sqrt(sum(real_energy) / sum(y_energy)),
        rms_worst=max(per),
        rms_per_matrix=per,
        matrix_count=groups,
        vectors_per_matrix=nv,
        inrange_crest_regenerated_rms=crest,
        inrange_crest_deterministic_rms=det,
        aligned_rms=relative(out[:, 0], target[0]),
        null_absolute_rms=float(np.sqrt(np.mean(out[:, 1] ** 2))),
        fullscale_positive_rms=relative(out[:, 2], target[2]),
        signed_headroom=d.clip,
        target_crest_value=10 / sqrt(N),
        port_photons=b.port_photons,
        timing=sc,
        notes="Matched data/pump velocity. Uniform QPM main and side lobes, three-wave back-action, finite operands, exact linear idler slip. Fixed weak-edge equalization. Bright native comb regeneration. Fixed sorter loss and efficiency need measurement.",
    )
    if valid:
        result.update(
            phase_3deg_rms=sqrt(sum(phase_energy) / sum(y_energy)),
            refinement=refine_error,
            crest_refinement=hard_refine,
            crest_refinement_sequence=crest_convergence,
            crest_refined_manley_rowe_relative_drift=invariants,
        )
        # Three independent bounded sign probes on the same near-cancelling
        # rank-one matrix distinguish the coherent crest from generic signs.
        result["sign_probes_same_matrix_rms"] = relative(read(run(w, ch)), ch @ w.T)
        named = {}
        for name, (w, x) in challenge_cases(seed).items():
            truth = x @ w.T
            output = read(run(w, x, True))
            err = output - truth
            m = dict(
                relative_rms=relative(output, truth),
                absolute_rms=float(np.sqrt(np.mean(err**2))),
                target_max=float(np.max(abs(truth))),
            )
            zr = ~np.any(w, axis=1)
            if zr.any():
                m["zero_rows_absolute_rms"] = float(np.sqrt(np.mean(err[..., zr] ** 2)))
            if name == "aligned_and_cancelling":
                m["aligned_absolute_rms"] = float(np.sqrt(np.mean(err[:, 0] ** 2)))
                m["null_absolute_rms"] = float(np.sqrt(np.mean(err[:, 1] ** 2)))
            named[name] = m
        result["challenge"] = named
        result["same_launch_flat_control"] = matched_flat(c, par, seed)
    return result


def evaluate(c, seed):
    return score(c, seed)


def validate(c, seed):
    return score(c, seed, True)


def propose(rng, parent=None, single=False):
    from search_rows import schedules

    options = schedules()
    if single:
        options = [s for s in options if s[:2] == ("iq", 2)]
    for _ in range(150):
        s = options[rng.integers(len(options))]
        fresh = dict(zip(SCHEDULE_KEYS, s))
        fresh.update(
            slope=float(rng.choice((1, 4))),
            peak_fraction=float(rng.choice((0.5, 1.0))),
            walk=float(rng.choice((0.04, 0.065, 0.1, 0.15, 0.22, 0.3, 0.4, 0.5, 0.65, 0.8))),
            wide=bool(rng.random() < 0.3),
            aperture=str(rng.choice(("full", "dual", "extended"))),
            read_rms=float(rng.choice((0.045, 0.055, 0.065, 0.075, 0.085, 0.095, 0.105))),
            power_scale=float(rng.choice((0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0))),
            calibration="depth",
            steps=4,
        )
        if single:
            fresh.update(
                projection="single",
                walk=float(rng.choice((0.15, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0))),
                power_scale=float(
                    rng.choice((0.05, 0.09, 0.15, 0.22, 0.35, 0.55, 0.8, 1.0, 1.4, 2.0))
                ),
            )
        if parent is None:
            c = fresh
        else:
            c = dict(parent)
            key = rng.choice(
                (
                    "schedule",
                    "slope",
                    "peak_fraction",
                    "walk",
                    "wide",
                    "aperture",
                    "read_rms",
                    "power_scale",
                )
            )
            if key == "schedule":
                c.update({k: fresh[k] for k in SCHEDULE_KEYS})
            else:
                c[key] = fresh[key]
        try:
            sc, tile, d, b, _, _, peak, slope = ledger(c)
            if slope / peak > 0.25:
                return c
        except ValueError:
            continue
    return propose(rng, single=single)


def main():
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--optimize", type=int, default=0)
    ap.add_argument("--seed", type=int, default=51091)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--test", action="store_true")
    ap.add_argument(
        "--one-idler",
        action="store_true",
        help="Two real rows in the conjugate quadratures of one selected mode.",
    )
    ap.add_argument(
        "--validate", type=Path, help="Read search JSONL and check a diverse set of finalists."
    )
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    if args.test:
        from pump_reuse import empty_idler_mix

        # A separate exact solution when all three velocities match.
        n = 512
        z = rng.normal(size=(3, n)) + 1j * rng.normal(size=(3, n))
        p = rng.normal(size=(3, n)) + 1j * rng.normal(size=(3, n))
        k = 0.17
        aa, pp, ii = mix(z, p, k, propagators(n, 1, 0.0, 0.0, 24), 24)
        A, P, I = empty_idler_mix(z, p, k)
        for got, want in ((aa, A), (pp, P), (ii, I)):
            np.testing.assert_allclose(got, want, atol=1.5e-4)
        for enc, r, aperture, single in (
            ("iq", 2, "full", False),
            ("iq", 4, "dual", False),
            ("real", 4, "extended", False),
            ("iq", 2, "dual", True),
        ):
            c = dict(
                encoding=enc,
                rows=r,
                group=64,
                rate=0.5,
                topology="straight",
                stations=64 // r,
                power_scale=1.0,
                read_rms=0.075,
                slope=4.0,
                wide=False,
                peak_fraction=0.5,
                walk=0.22,
                aperture=aperture,
                steps=4,
            )
            if single:
                c.update(projection="single", walk=1.0)
            par = ledger(c)
            sc, tile, d, b, powers, duty, peak, slope = par
            w, x = operands(rng, 2)
            sx, sy = rng.choice([-1.0, 1.0], size=(2, N))
            weak = tuple(
                [
                    *par[:3],
                    replace(b, transfer=b.transfer * 1e-6, signal=b.signal * 1e-12),
                    *par[4:],
                ]
            )
            actual = propagate(c, weak, w, x, sx, sy)
            assert np.linalg.norm(actual.real - x @ w.T) / np.linalg.norm(x @ w.T) < 0.0003
            coarse, drift = propagate(c, par, w, x, sx, sy, diagnostics=True)
            fine, fdrift = propagate(c, par, w, x, sx, sy, True, True)
            assert np.linalg.norm(coarse - fine) / np.linalg.norm(x @ w.T) < 0.001
            assert fdrift < 1e-7
        print(
            "Verified depleted matched-velocity reference, weak signed dense maps, three collection schemes, edge ripple, conservation and grid convergence."
        )
    if args.optimize:
        if not args.output:
            ap.error("--output is needed for the optimization audit")
        fronts = {}
        seen = set()
        with args.output.open("x") as log:
            for i in range(args.optimize):
                parent = None
                if fronts and rng.random() < 0.72:
                    g = list(fronts.values())[rng.integers(len(fronts))]
                    parent = g[rng.integers(len(g))][0]
                for _ in range(12):
                    c = propose(rng, parent, args.one_idler)
                    key = json.dumps(c, sort_keys=True)
                    if key not in seen:
                        break
                seen.add(key)
                r = evaluate(c, args.seed + 718)
                q = max(r["rms"], r["inrange_crest_regenerated_rms"], r["null_absolute_rms"])
                if c["wide"]:
                    q = max(q, r["fullscale_positive_rms"])
                point = np.array([r["energy_fj_mac"], q, r["guides"]])
                group = (c["slope"], c["peak_fraction"], c["wide"], c["rate"])
                f = fronts.setdefault(group, [])
                if not any(np.all(p <= point) for _, p in f):
                    f[:] = [(a, p) for a, p in f if not np.all(point <= p)]
                    f.append((c, point))
                print(
                    json.dumps(dict(config=c, result=r, score_error=q, trial=i), allow_nan=False),
                    file=log,
                    flush=True,
                )
        print(f"Evaluated {args.optimize} selective SFG designs.")
    if args.validate:
        inp = [json.loads(line) for line in args.validate.read_text().splitlines()]
        picks = {}
        for slope in (1, 4):
            for frac in (0.5, 1.0):
                for wide in (False, True):
                    candidates = [
                        x
                        for x in inp
                        if x["config"]["slope"] == slope
                        and x["config"]["peak_fraction"] == frac
                        and x["config"]["wide"] == wide
                    ]
                    if not candidates:
                        continue
                    passers = [x for x in candidates if x["score_error"] < 0.10]
                    for tag, rows, key in (
                        ("weakest stress", candidates, lambda x: x["score_error"]),
                        ("least energy passing", passers, lambda x: x["result"]["energy_fj_mac"]),
                        (
                            "fewest guides passing",
                            passers,
                            lambda x: (x["result"]["guides"], x["result"]["energy_fj_mac"]),
                        ),
                    ):
                        if rows:
                            c = min(rows, key=key)["config"]
                            picks.setdefault(json.dumps(c, sort_keys=True), [c, []])[1].append(tag)
        with args.output.open("x") as log:
            for c, tags in picks.values():
                r = validate(c, args.seed)
                print(
                    json.dumps(dict(config=c, result=r, selected_for=tags), allow_nan=False),
                    file=log,
                    flush=True,
                )
        print(
            f"Validated {len(picks)} configs on eight dense matrices and the common structured panel."
        )


if __name__ == "__main__":
    main()
