"""Verify native CRT selectors including a cyclic AWGR on full raw DFG fields."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.fft import fft, ifft, fftfreq

from native_guards import target_matrix, packet_envelope, norm_error


def split_grid(grid, modulus, tile_width):
    groups = [grid[grid % modulus == r] for r in range(modulus)]
    if tile_width is None:
        return [groups]
    return [
        [g[lo : lo + tile_width] for g in groups]
        for lo in range(0, max(map(len, groups)), tile_width)
    ]


def schedule(grid, p, r, cap, mode):
    ip = split_grid(grid, p, cap)
    op = split_grid(grid, r, cap)
    out = []
    for inputs in ip:
        for outputs in op:
            if mode == "awgr":
                for t in range(r):
                    out.append(
                        [
                            (a, (t - a) % r, inputs[a], outputs[(t - a) % r])
                            for a in range(p)
                            if len(inputs[a]) and len(outputs[(t - a) % r])
                        ]
                    )
            elif mode == "latin":
                active = [b for b in range(r) if len(outputs[b])]
                assert len(active) == p
                for t in range(p):
                    out.append(
                        [
                            (
                                a,
                                active[(t - a) % p],
                                inputs[a],
                                outputs[active[(t - a) % p]],
                            )
                            for a in range(p)
                            if len(inputs[a])
                        ]
                    )
    return out


def grid_case(n, puncture=False):
    if puncture:
        assert n == 64
        return np.array([i for i in range(71) if i % 9 != 8])
    return np.arange(n)


def ideal_basis(grid, p, r, cap, mode):
    n = len(grid)
    w = target_matrix(n, "dense", 61719)
    idx = {int(v): i for i, v in enumerate(grid)}
    ideal = np.zeros_like(w)
    count = np.zeros_like(w, dtype=np.int16)
    rows = schedule(grid, p, r, cap, mode)
    frequencies = set()
    raw = set()
    pumps_by_guide = [set() for _ in range(p)]
    wrong_accepted = 0
    raw_terms = 0
    max_per = 0
    min_per = n * n
    max_slot_union = 0
    for slot in rows:
        slot_union = set()
        for a, b, q, v in slot:
            vi = np.array([idx[int(x)] for x in v])
            qi = np.array([idx[int(x)] for x in q])
            ab = w[np.ix_(vi, qi)]
            their = v[:, None] + q
            assert len(np.unique(their)) == ab.size
            u = set(their.ravel())
            frequencies |= u
            slot_union |= u
            pumps_by_guide[a] |= u
            max_per = max(max_per, len(u))
            min_per = min(min_per, len(u))
            for j, q0 in enumerate(q):
                spectra = their - q0
                raw.update(spectra.ravel())
                marked = spectra % r == b
                raw_terms += marked.size
                wrong = marked.copy()
                wrong[:, j] = False
                wrong_accepted += int(wrong.sum())
                for k, h in zip(*np.where(marked)):
                    dest = int(spectra[k, h])
                    if dest in idx:
                        ideal[idx[dest], qi[j]] += ab[k, h]
                        count[idx[dest], qi[j]] += 1
        max_slot_union = max(max_slot_union, len(slot_union))
    assert np.all(count == 1), (count.min(), count.max())
    nvisit = sum(map(len, rows))
    served = [len(row) for row in rows]
    return dict(
        n=n,
        active=list(map(int, grid)),
        p=p,
        r=r,
        tile_cap=cap,
        mode=mode,
        active_nonlinear_guides=p,
        logical_time_slots=len(rows),
        nonempty_guide_visits=nvisit,
        useful_mac_per_visit=n * n / nvisit,
        visits_per_slot_hist={str(i): served.count(i) for i in set(served)},
        controls_native_real_entries=n * n,
        min_pump_tones_on_visit=min_per,
        max_pump_tones_on_visit=max_per,
        source_union_tones=len(frequencies),
        aggregate_pump_span_intervals=int(max(frequencies) - min(frequencies)),
        peak_simultaneous_distinct_pump_tones=max_slot_union,
        installed_guide_frequency_pairs=sum(map(len, pumps_by_guide)),
        raw_distinct_idler_frequencies=len(raw),
        raw_idler_low=int(min(raw)),
        raw_idler_high=int(max(raw)),
        wrong_raw_terms_on_selected_residue=wrong_accepted,
        tested_raw_terms=raw_terms,
        basis_error=norm_error(ideal, w),
    )


def field(
    grid,
    p,
    r,
    cap,
    shape,
    periods,
    reject,
    seed,
    mat,
    mode,
    nvec,
    edge=0.5,
    roll=0.65,
    guard=0,
):
    """Periodic-residue AWGR plus optical slot picker and loss-equalized adder.

    Each fixed transfer H_{a,t}(f) is linear and time invariant. H is applied
    to each source input's full train before the scheduled output picker. Real
    H supplies a compensated flat group delay. Input data gates and sum taps
    are phase-locked. The blank end vectors include amplifier-free packet tails.
    """
    n = len(grid)
    mx = int(grid[-1])
    nv = nvec
    floor = 10 ** (-reject / 20)
    w = target_matrix(n, mat, seed)
    rng = np.random.default_rng(seed + 41)
    x = rng.choice([-1.0, 1.0], size=(nv, n))
    ix = {int(v): i for i, v in enumerate(grid)}
    routes = schedule(grid, p, r, cap, mode)
    nt = len(routes)
    ns = 2 ** int(np.ceil(np.log2(2 * (2 * mx + 3))))
    env = packet_envelope(periods, ns, shape)
    sl = ns * (periods + guard)
    want = np.zeros((nv + 2, sl), complex)
    out = np.zeros_like(want)
    signal = x @ w.T
    want[1:-1, : len(env)] = (
        signal @ np.exp(2j * np.pi * grid[:, None] * np.arange(len(env))[None, :] / ns)
    ) * env
    for a in range(p):
        spec = np.zeros((nv, nt, ns), complex)
        selected = np.full(nt, -1, int)
        for t, slot in enumerate(routes):
            for lane, b, qi, vi in slot:
                if lane != a:
                    continue
                selected[t] = b
                ii = np.array([ix[int(v)] for v in qi])
                oi = np.array([ix[int(v)] for v in vi])
                prog = w[np.ix_(oi, ii)]
                pumps = qi[None, :] + vi[:, None]
                for j, q in enumerate(qi):
                    rr = (pumps - q).ravel() % ns
                    # Pump sums are unique for this active tile.
                    spec[:, t, rr] += x[:, ii[j], None] * prog.ravel()
        act = np.tile(ifft(spec, axis=-1) * ns, (1, 1, periods)) * env
        slots = np.zeros((nv + 2, nt, sl), complex)
        slots[1:-1, :, : len(env)] = act
        z = fft(slots.ravel())
        f = fftfreq(len(z), 1 / ns)
        # Each input sees r distinct physical output transfer functions. The
        # same-port AWGR implementation needs one r:1 slot switch downstream.
        for b in range(r):
            pick = selected == b
            if not np.any(pick):
                continue
            # Represent a globally periodic transfer around the occupied
            # optical bandwidth. Frequency is measured in grid pitches.
            dist = abs((f - b + r / 2) % r - r / 2)
            u = np.clip((dist - (edge - roll / 2)) / roll, 0, 1)
            hh = floor + (1 - floor) * (0.5 + 0.5 * np.cos(np.pi * u))
            yf = ifft(z * hh).reshape(slots.shape)
            out += yf[:, pick, :].sum(axis=1)
    proj = np.vdot(want, out) / np.vdot(want, want)
    return dict(
        full_packet_rms=norm_error(out, want),
        projected_gain_db=float(20 * np.log10(abs(proj))),
        precision_seed=seed,
        active_periods=periods,
        envelope=shape,
        blank_periods=guard,
        signed_target=mat,
        rejection_db=reject,
        physical_mode=mode,
        native_n=n,
        active_max=int(grid.max()),
        nvec=nvec,
        edge_in_grid=edge,
        roll_in_grid=roll,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["basis", "wave"], default="basis")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--nvec", type=int, default=6)
    ap.add_argument("--seed", type=int, default=5621)
    args = ap.parse_args()
    with args.output.open("w") as out:

        def write(row):
            out.write(json.dumps(row) + "\n")
            out.flush()

        if args.mode == "basis":
            cases = [
                (n, punc, p, r, c, m)
                for n, punc, p, r, c, m in [
                    (64, False, 8, 9, 8, "awgr"),
                    (64, True, 8, 9, 8, "latin"),
                    (64, True, 8, 9, 8, "awgr"),
                    (128, False, 8, 9, 8, "awgr"),
                    (256, False, 8, 9, 8, "awgr"),
                    (64, False, 8, 9, 4, "awgr"),
                ]
            ]
            for n, punc, p, r, c, m in cases:
                write(ideal_basis(grid_case(n, punc), p, r, c, m))
        else:
            for punct in (False, True) if args.n == 64 else (False,):
                mode = "latin" if punct else "awgr"
                for periods, shape, db, mat in itertools.product(
                    [1, 2, 4, 8], ["rect", "hann"], [30, 40], ["dense", "anti"]
                ):
                    write(
                        field(
                            grid_case(args.n, punct),
                            8,
                            9,
                            8,
                            shape,
                            periods,
                            db,
                            args.seed,
                            mat,
                            mode,
                            args.nvec,
                        )
                    )


if __name__ == "__main__":
    main()
