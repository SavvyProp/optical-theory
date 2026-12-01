"""Parallel native Fourier rails with exact anti-diagonal frequency programs.

An 8-tooth interleaved data rail is coded into eight signed/complex visits.
Each pump address resolves the weights of all native pairs with the same
input+output frequency. Supports both zero-padded and 64-address schedules.
"""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.linalg import hadamard
from scipy.fft import fft, ifft, fftfreq

from native_guards import target_matrix, norm_error, packet_envelope


def codes(a, scheme):
    if scheme == "walsh":
        return hadamard(a).astype(float)
    return np.exp(-2j * np.pi * np.outer(np.arange(a), np.arange(a)) / a)


def find_subset(table, active):
    size = len(active)
    best = None
    for sel in combinations(range(len(table)), size):
        basis = table[np.ix_(sel, active)].T
        sv = np.linalg.svd(basis, compute_uv=False)
        if sv[-1] < 1e-10:
            continue
        objective = float(np.sum(1 / sv**2))
        if best is None or objective < best[0] - 1e-10:
            best = (objective, np.array(sel), float(sv[0] / sv[-1]))
    return best[1:]


def compile_rail(w, p, scheme, layout):
    n = len(w)
    a = 8
    s = n // a
    q = p + s * np.arange(a)
    table = codes(a, scheme)
    addresses = np.arange(q[0], q[-1] + n)
    mask = np.zeros((a, len(addresses)), complex)
    programmed = np.zeros((a, len(addresses)), bool)
    group_offsets = {}
    worst = 1.0
    for z, u in enumerate(addresses):
        rows = u - q
        valid = (rows >= 0) & (rows < n)
        all_amps = np.zeros(a)
        all_amps[valid] = w[rows[valid], q[valid]]
        indices = np.flatnonzero(valid)
        if layout == "padding":
            mask[:, z] = table.conj() @ all_amps / a
            programmed[:, z] = True
            continue
        key = tuple(indices.tolist())
        if key not in group_offsets:
            subset, cond = find_subset(table, indices)
            group_offsets[key] = (subset, 0)
            worst = max(worst, cond)
        subset, epoch = group_offsets[key]
        # Walsh translations preserve singular values; likewise DFT phase shifts.
        sel = (subset ^ epoch) if scheme == "walsh" else (subset + epoch) % a
        group_offsets[key] = (subset, (epoch + 1) % a)
        mask[sel, z] = np.linalg.solve(table[np.ix_(sel, indices)].T, all_amps[indices])
        programmed[sel, z] = True
    return q, addresses, mask, table, programmed, worst


def coefficients(w, scheme, layout):
    n = len(w)
    a = 8
    ports = n // a
    if n != 64:
        raise ValueError("this audit focuses on eight physical data rails")
    allprog = []
    maxcnt = 0
    mincnt = 10**6
    rmin = -(n - ports)
    rmax = n - 1 + n - ports
    response = np.zeros((rmax - rmin + 1, n), complex)
    weights = 0
    peak = 0.0
    maxcond = 1.0
    for p in range(ports):
        q, u, pump, table, used, cond = compile_rail(w, p, scheme, layout)
        for j, qq in enumerate(q):
            response[u - qq - rmin, qq] += table[:, j] @ pump
        cnt = used.sum(axis=1)
        maxcnt = max(maxcnt, int(cnt.max()))
        mincnt = min(mincnt, int(cnt.min()))
        weights += np.sum(abs(pump) ** 2)
        peak = max(peak, float((abs(pump) ** 2).sum(axis=1).max()))
        maxcond = max(maxcond, cond)
        allprog.append((q, u, pump, table))
    desired = np.zeros_like(response)
    desired[-rmin : -rmin + n] = w
    return (
        dict(
            native_basis_error=norm_error(response[-rmin : -rmin + n], w),
            full_band_error=norm_error(response, desired),
            out_of_band_spur_energy_over_desired=float(
                np.linalg.norm(response - desired) ** 2 / np.linalg.norm(w) ** 2
            ),
            pump_norm_sq_over_raw_target_norm_sq=float(weights / np.sum(w * w)),
            peak_mask_energy_over_raw_target=float(peak / np.sum(w * w)),
            active_pump_max=maxcnt,
            active_pump_min=mincnt,
            worst_minor_condition=maxcond,
        ),
        allprog,
    )


def temporal(w, x, compiled, shape, periods, edge_db, phase_sd, delay_mode, seed):
    """Perfect group alignment or a physical delay applied to the DATA envelope.

    Data windows are emitted anew from the rail in this linear superposition
    audit. The selector following the final sum is a single broadband native
    filter. Delay mode accounts for envelope displacement, but not hard switch
    truncation or adjacent resonant-slot leakage.
    """
    n = len(w)
    nv = len(x)
    ns = 256
    sl = periods * ns
    env = packet_envelope(periods, ns, shape)
    # A zero slot at each end records filter tails of the repeated output train.
    target = np.zeros((nv + 2, sl), complex)
    phases = np.exp(2j * np.pi * np.arange(n)[:, None] * np.arange(sl)[None, :] / ns)
    target[1:-1] = (x @ w.T @ phases) * env
    raw = np.zeros_like(target)
    rng = np.random.default_rng(seed + 3)
    for q, u, pump, table in compiled:
        s = q[1] - q[0]
        for c in range(len(q)):
            # In the DFT+ramp case choose symmetric representative delays.
            step_c = c if c <= 3 else c - 8
            shift = -step_c / (s * len(q)) if delay_mode else 0.0
            phase = np.exp(1j * np.deg2rad(phase_sd) * rng.normal())
            coeff = np.zeros((nv, ns), complex)
            for j, qq in enumerate(q):
                coeff[:, (u - qq) % ns] += (
                    x[:, qq, None].conj() * pump[c, :] * table[c, j] * phase
                )
            short = np.tile(ifft(coeff, axis=-1) * ns, (1, periods))
            if shift:
                # Fractional delay interpolates the same envelope with zeros
                # beyond the window; the next/previous vector carries its tail.
                t = np.arange(sl) / ns
                m = t - shift
                interpolated = np.interp(m, t, env, left=0.0, right=0.0)
                overflow = np.interp(m - periods, t, env, left=0.0, right=0.0)
                underflow = np.interp(m + periods, t, env, left=0.0, right=0.0)
                raw[1:-1] += short * interpolated
                raw[2:] += short * underflow
                raw[:-2] += short * overflow
            else:
                raw[1:-1] += short * env
    if edge_db is None:
        out = raw
    else:
        f = fftfreq(raw.size, 1 / ns)
        d = np.maximum(0, np.maximum(-f, f - (n - 1)))
        u = np.clip((d - 0.175) / 0.65, 0, 1)
        h = 10 ** (-edge_db / 20) + (1 - 10 ** (-edge_db / 20)) * (
            0.5 + 0.5 * np.cos(np.pi * u)
        )
        out = ifft(fft(raw.ravel()) * h).reshape(raw.shape)
    proj = np.vdot(target, out) / np.vdot(target, target)
    return dict(
        full_optical_waveform_rms=norm_error(out, target),
        projected_gain_db=float(20 * np.log10(abs(proj))),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", type=int, default=4)
    args = ap.parse_args()
    with args.out.open("w") as dst:
        for index in range(args.seeds):
            seed = 1147 + index
            for mat in ("dense", "orthogonal", "anti", "positive"):
                if index and mat in ("anti", "positive"):
                    continue
                w = target_matrix(64, mat, seed)
                x = np.random.default_rng(seed + 11).choice([-1.0, 1.0], size=(10, 64))
                for scheme in ("dft", "walsh"):
                    for layout in ("padding", "reduced"):
                        bas, compiler = coefficients(w, scheme, layout)
                        for shape in ("rect", "hann"):
                            for periods in (1, 2):
                                for delay in (
                                    [False, True] if scheme == "dft" else [False]
                                ):
                                    for noise in (0.0, 2.0):
                                        # Padded masks already cancel over the whole raw band.
                                        filt = None if layout == "padding" else 30
                                        stats = temporal(
                                            w,
                                            x,
                                            compiler,
                                            shape,
                                            periods,
                                            filt,
                                            noise,
                                            delay,
                                            seed,
                                        )
                                        row = dict(
                                            seed=seed,
                                            matrix=mat,
                                            code=scheme,
                                            mask_layout=layout,
                                            envelope=shape,
                                            periods=periods,
                                            delay_envelope=delay,
                                            sigma_visit_phase_degrees=noise,
                                            broadband_edge_rejection_db=filt,
                                            **bas,
                                            **stats
                                        )
                                        dst.write(json.dumps(row) + "\n")
                                        dst.flush()


if __name__ == "__main__":
    main()
