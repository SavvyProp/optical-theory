"""Native line and finite-packet crosstalk for folded DFG tiles.

An input tile contains p+j*s, 0<=j<a. Output tiles contain contiguous bands
of b teeth. Each W block programs the distinct sum addresses. Frequencies,
delays and filter offsets are expressed in units of the native comb pitch.
"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.fft import fft, ifft, fftfreq


def norm_error(out, want):
    return float(np.linalg.norm(out - want) / np.linalg.norm(want))


def pupil_groups(n, a, s):
    if n % (a * s):
        raise ValueError("input groups must cover the comb exactly")
    p = np.arange(s)[:, None] + s * np.arange(a)[None, :]
    return np.concatenate([p + offset for offset in range(0, n, a * s)])


def line_operator(w, a, b, s, h, inverse=False):
    """Equal, same-phase leakage amplitude outside each band, unity in-band.

    All pairs with the same input packet and pump frequency form one class.
    This returns the coherent native coefficient matrix or its exact predistortion.
    """
    n = len(w)
    if b > s:
        raise ValueError("pump collisions inside tile")
    result = np.zeros_like(w, dtype=np.result_type(w, h))
    for group in pupil_groups(n, a, s):
        sums = np.arange(n)[:, None] + group[None, :]
        addresses, inv, sizes = np.unique(
            sums.ravel(), return_inverse=True, return_counts=True
        )
        ww = w[:, group].ravel()
        class_sum = np.zeros(len(addresses), dtype=w.dtype)
        np.add.at(class_sum, inv, ww)
        if inverse:
            write = (ww - h * class_sum[inv] / (1 + (sizes[inv] - 1) * h)) / (1 - h)
        else:
            write = (1 - h) * ww + h * class_sum[inv]
        result[:, group] = write.reshape(n, a)
    return result


def line_checks(w, a, b, s, h):
    adjusted = line_operator(w, a, b, s, h, inverse=True)
    raw = line_operator(w, a, b, s, h)
    corrected = line_operator(adjusted, a, b, s, h)
    drift = h * 1.1 * np.exp(1j * np.deg2rad(10))
    after_drift = line_operator(adjusted.astype(complex), a, b, s, drift)
    return {
        "blind_native_line_rms": norm_error(raw, w),
        "calibrated_native_line_rms": norm_error(corrected, w),
        "native_line_rms_after_10pct_10degree_stopband_drift": norm_error(
            after_drift, w
        ),
        "relative_weight_energy_with_correction": float(
            (np.linalg.norm(adjusted) / np.linalg.norm(w)) ** 2
        ),
    }


def floor_filter(f, b, edge, roll, floor):
    """Zero-phase command-plane filter, with an implicit compensable bulk delay."""
    d = np.maximum(0, np.maximum(-f, f - (b - 1)))
    u = np.clip((d - (edge - roll / 2)) / roll, 0, 1)
    return floor + (1 - floor) * (0.5 + 0.5 * np.cos(np.pi * u))


def packet_envelope(periods, ns, shape):
    u = (np.arange(periods * ns) + 0.5) / (periods * ns)
    if shape == "rect":
        g = np.ones_like(u)
    elif shape == "hann":
        g = np.sin(np.pi * u) ** 2
    elif shape == "sine":
        g = np.sin(np.pi * u)
    else:
        raise ValueError(shape)
    return g / np.sqrt(np.mean(g * g) * periods)


def target_matrix(n, label, seed):
    rng = np.random.default_rng(seed)
    if label == "dense":
        w = rng.normal(size=(n, n))
        w /= np.linalg.norm(w, axis=1)[:, None]
    elif label == "orthogonal":
        w = np.linalg.qr(rng.normal(size=(n, n)))[0]
    elif label == "anti":
        w = np.fliplr(np.eye(n))
    elif label == "identity":
        w = np.eye(n)
    elif label == "positive":
        w = np.ones((n, n)) / np.sqrt(n)
    else:
        raise ValueError(label)
    return w


def schedule(n, a, b, s, lanes):
    """Time-division outer panels, then a cyclic input ring of at most lanes.

    Each output band holds its own normalized accumulator for its active panel.
    Additional panels require input replay, optical buffering and filters.
    """
    groups = pupil_groups(n, a, s)
    pin, pout = len(groups), n // b
    if pin % lanes or pout % lanes:
        raise ValueError("this numerical schedule requires full panels")
    t = np.arange(pin)
    ports = np.arange(pout)[:, None] % lanes
    visit = (t // lanes) * lanes + (ports - (t % lanes)) % lanes
    return groups, visit


def trains(w, x, a, b, s, streams=8):
    """Complete idler comb within each physical output band's rotating frame."""
    nv, n = x.shape
    pupils, visit = schedule(n, a, b, s, streams)
    pin = len(pupils)
    offsets = np.arange(b)[None, :] + s * np.arange(1 - a, a)[:, None]
    for g, sequence in enumerate(visit):
        rows = w[g * b : (g + 1) * b]
        coeff = np.zeros((nv, pin, 2 * a - 1, b), complex)
        for t, p in enumerate(sequence):
            block = rows[:, pupils[p]]
            data = x[:, pupils[p]].conj()
            for d in range(1 - a, a):
                lo = max(0, -d)
                hi = min(a, a - d)
                coeff[:, t, d + a - 1] = data[:, lo:hi] @ block[:, lo + d : hi + d].T
        yield g, offsets, coeff


def waveform(
    w,
    x,
    a,
    b,
    s,
    periods,
    shape,
    edge,
    roll,
    floor,
    calibrate,
    guard,
    streams=8,
    relative_phase=None,
    passive_mux=False,
):
    """Route each raw slot, synchronize all slots of a vector, sum full waveforms.

    Consecutive independent vectors share the same W. The train includes a
    blank vector at either end to test leakage across completed-vector frames.
    The program for folded widths assumes an independently band-centered
    extraction response for each logical output panel and ideal packet buffers.
    """
    n = len(w)
    nv = len(x)
    pin = n // a
    # Include global native carriers and both extreme parasitic wings.
    direct_bw = 2 * (n + b + s * (a - 1))
    ns = 2 ** int(np.ceil(np.log2(direct_bw)))
    env = packet_envelope(periods, ns, shape)
    slot_len = ns * (periods + guard)
    target = np.zeros((nv + 2, slot_len), complex)
    native = np.zeros((nv, n), complex)
    native[:] = x @ w.T
    cycles = np.arange(ns * periods) / ns
    phase = np.exp(2j * np.pi * np.arange(n)[:, None] * cycles[None, :])
    target[1:-1, : len(env)] = (native @ phase) * env
    assembled = np.zeros_like(target)

    def output_normalization(frequency):
        acc = np.zeros_like(frequency, dtype=float)
        for group in range(n // b):
            local = floor_filter(frequency - group * b, b, edge, roll, floor)
            acc += local * local
        return np.maximum(1.0, np.sqrt(acc))

    goal = w
    if passive_mux:
        goal = w * output_normalization(np.arange(n))[:, None]
    write = line_operator(goal, a, b, s, floor, inverse=True) if calibrate else goal
    for g, offsets, coef in trains(write, x, a, b, s, streams):
        if relative_phase is not None:
            coef *= relative_phase[g][None, :, None, None]
        coeff = np.zeros((nv, pin, ns), complex)
        coeff[:, :, offsets % ns] = coef
        raw = ifft(coeff, axis=-1) * ns
        active = np.tile(raw, (1, 1, periods)) * env
        slots = np.zeros((nv + 2, pin, slot_len), complex)
        slots[1:-1, :, : len(env)] = active
        raw_vec = slots.ravel()
        f = fftfreq(len(raw_vec), 1 / ns)
        h = floor_filter(f, b, edge, roll, floor)
        if passive_mux:
            global_f = (f + g * b + ns / 2) % ns - ns / 2
            h /= output_normalization(global_f)
        out = ifft(fft(raw_vec) * h).reshape(slots.shape)
        centered = out.sum(axis=1)
        local_carrier = np.exp(2j * np.pi * (g * b) * np.arange(slot_len) / ns)
        assembled += centered * local_carrier
    proj = np.vdot(target, assembled) / np.vdot(target, target)
    residual = assembled - target
    want_power = np.sum(abs(target[1:-1]) ** 2, axis=1)
    error_power = np.sum(abs(residual[1:-1]) ** 2, axis=1)
    nonzero = want_power > np.finfo(float).eps ** 2 * want_power.max()
    ratios = error_power[nonzero] / want_power[nonzero]
    null_error = error_power[~nonzero].max(initial=0) / want_power.mean()
    return dict(
        incident_weight_norm_ratio=float(
            np.linalg.norm(write) ** 2 / np.linalg.norm(w) ** 2
        ),
        full_field_rms=norm_error(assembled, target),
        projected_gain_db=float(20 * np.log10(abs(proj))),
        projected_phase_degrees=float(np.rad2deg(np.angle(proj))),
        nonzero_target_vectors=int(nonzero.sum()),
        max_null_output_relative_to_typical_field=float(np.sqrt(null_error)),
        median_vector_rms=float(np.sqrt(np.median(ratios))),
        max_vector_rms=float(np.sqrt(np.max(ratios))),
        blank_frame_tail_energy_over_target=float(
            np.sum(abs(assembled[[0, -1]]) ** 2) / np.sum(abs(target) ** 2)
        ),
    )


def coarse_stats(n, a, b, s, streams=8):
    pin, pout = n // a, n // b
    return dict(
        n=n,
        input_teeth=a,
        output_teeth=b,
        input_stride=s,
        input_packets=pin,
        output_bands=pout,
        installed_guides=streams,
        guide_visits=pin * pout,
        slot_count=(pin * pout + streams - 1) // streams,
        native_frequencies=n,
        pump_tones_per_tile=a * b,
        single_tile_pump_span_intervals=(a - 1) * s + b - 1,
        aggregate_programmable_pump_span_intervals=2 * (n - 1),
        native_spur_gap_intervals=s - b + 1,
        iid_raw_spurious_to_desired_power=a - 1,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["lines", "wave"], default="lines")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--wave-seed", type=int, default=312191)
    parser.add_argument("--wave-n", type=int, default=64)
    parser.add_argument("--wave-nvec", type=int, default=8)
    parser.add_argument(
        "--wave-design", choices=["screen", "followup"], default="screen"
    )
    args = parser.parse_args()
    with args.output.open("w") as out:

        def write(row):
            out.write(json.dumps(row) + "\n")
            out.flush()

        if args.mode == "lines":
            for n, (a, b) in itertools.product(
                [64, 128, 256], [(8, 8), (4, 8), (8, 4), (4, 4)]
            ):
                for s in sorted(set([8, n // a])):
                    if n % (a * s):
                        continue
                    for db, seed, label in itertools.product(
                        [20, 30, 40, 50],
                        range(341, 345),
                        ["dense", "anti", "identity", "positive", "orthogonal"],
                    ):
                        if label in ("anti", "identity", "positive") and seed != 341:
                            continue
                        w = target_matrix(n, label, seed)
                        h = 10 ** (-db / 20)
                        write(
                            dict(
                                **coarse_stats(n, a, b, s),
                                rejection_db=db,
                                seed=seed,
                                matrix=label,
                                **line_checks(w, a, b, s, h)
                            )
                        )
        else:
            n = args.wave_n
            rng = np.random.default_rng(args.wave_seed + 1)
            data = rng.choice([-1.0, 1.0], size=(args.wave_nvec, n))
            if args.wave_design == "screen":
                sweep = itertools.product(
                    [(8, 8), (4, 8), (8, 4)],
                    [1, 2, 4],
                    ["rect", "hann"],
                    [False, True],
                    ["dense", "anti"],
                    [0],
                    [30],
                )
            else:
                sweep = itertools.product(
                    [(8, 8), (4, 8), (8, 4), (4, 4)],
                    [1, 2, 3, 4],
                    ["rect", "sine", "hann"],
                    [True],
                    ["dense", "orthogonal", "positive", "anti"],
                    [0, 1],
                    [30, 40],
                )
            for (a, b), periods, shape, cal, label, gap, db in sweep:
                s = n // a
                # Midpoint between center and nearest spur, relaxed by the margin.
                # The roll leaves flat tops and stopbands at tooth centers.
                edge = (s - b + 1) / 2
                roll = min(1.5, 0.65 * (s - b + 1))
                floor = 10 ** (-db / 20)
                w = target_matrix(n, label, args.wave_seed)
                metrics = waveform(
                    w, data, a, b, s, periods, shape, edge, roll, floor, cal, gap
                )
                write(
                    dict(
                        **coarse_stats(n, a, b, s),
                        rejection_db=db,
                        seed=args.wave_seed,
                        matrix=label,
                        entries_calibrated=cal,
                        pump_periods=periods,
                        guard_blank_periods=gap,
                        envelope=shape,
                        edge_bins=edge,
                        roll_bins=roll,
                        nvec=len(data),
                        **metrics
                    )
                )


if __name__ == "__main__":
    main()
