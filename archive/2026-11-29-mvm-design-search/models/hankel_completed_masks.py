"""Compile full-output masked Hankel sums with matrix-dependent input masks.

Complex-amplitude masks permit 32 visits generically at N=128. The completion
can require extreme pump amplitudes. A regularized fit of phase-only masks
optimizes error and normalized pump cost without attenuating the data.
"""

import argparse
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy import linalg, optimize

from hankel_fourier_sum import compile_slots


def stagger(w):
    n = len(w)
    if w.shape != (n, n) or n % 4:
        raise ValueError("Use a real square matrix with dimension divisible by four.")
    ii, cc = np.indices(w.shape)
    vals = np.zeros((2 * n - 1, n))
    known = np.zeros_like(vals, bool)
    vals[ii + cc, cc] = w
    known[ii + cc, cc] = True
    return vals, known


def truncated_ramps(w, slots):
    """Least-squares fixed linear ramps on a 2K grid; no dynamic input mask."""
    vals, known = stagger(w)
    n = len(w)
    q = 2 * slots
    if not n // 2 <= q <= n:
        raise ValueError("The audited pair-alias construction uses N/2 ≤ 2K ≤ N.")
    c = np.arange(n)
    count = np.zeros((len(vals), q))
    folded = np.zeros_like(count)
    for j in c:
        folded[:, j % q] += (-1.0) ** (j // q) * vals[:, j]
        count[:, j % q] += known[:, j]
    np.divide(folded, count, out=folded, where=count > 0)
    masks = np.exp(2j * np.pi * np.outer(np.arange(slots) + 0.5, c) / q)
    pumps = (2 / q) * (masks[:, :q].conj() @ folded.T)
    return masks, pumps


def balanced_factors(u, v):
    # An invertible change of rank coordinates preserves all products.
    left, ru = linalg.qr(u, mode="economic")
    right, rv = linalg.qr(v, mode="economic")
    a, sv, bt = linalg.svd(ru @ rv.T, full_matrices=False)
    return (left @ a) * np.sqrt(sv), (right @ bt.T) * np.sqrt(sv)


def completed_program(w):
    """Grow a generic rank-N/2 completion from a central, fully specified square."""
    vals, known = stagger(w)
    m, n = vals.shape
    rank = n // 2
    start = rank // 2
    cols = start + np.arange(rank)
    rows = start + rank - 1 + np.arange(rank)
    left, sv, right = linalg.svd(vals[np.ix_(rows, cols)], full_matrices=False)
    u, v = np.zeros((m, rank)), np.zeros((n, rank))
    u[rows] = left * np.sqrt(sv)
    v[cols] = right.T * np.sqrt(sv)
    solved_u = np.zeros(m, bool)
    solved_v = np.zeros(n, bool)
    solved_u[rows] = True
    solved_v[cols] = True
    condition = sv[0] / sv[-1]
    while not np.all(solved_v):
        before = solved_u.sum() + solved_v.sum()
        for a, b, solved, other, mask, x in (
            (u, v, solved_u, solved_v, known, vals),
            (v, u, solved_v, solved_u, known.T, vals.T),
        ):
            for j in np.flatnonzero(~solved & (mask[:, other].sum(axis=1) >= rank)):
                active = mask[j] & other
                mat = b[active]
                norms = np.linalg.norm(mat, axis=1)
                coeffs, _, _, sing = linalg.lstsq(
                    mat / norms[:, None], x[j, active] / norms, cond=1e-18
                )
                a[j] = coeffs
                solved[j] = True
                condition = max(condition, sing[0] / sing[-1])
        if before == solved_u.sum() + solved_v.sum():
            raise ArithmeticError("The known-entry pattern did not grow from the core.")
        u[solved_u], v[solved_v] = balanced_factors(u[solved_u], v[solved_v])
    for j in np.flatnonzero(~solved_u):
        active = known[j]
        u[j] = linalg.lstsq(v[active], vals[j, active], cond=1e-16)[0]
    u, v = balanced_factors(u, v)
    d = (v[:, ::2] - 1j * v[:, 1::2]).T
    h = (u[:, ::2] + 1j * u[:, 1::2]).T
    scale = np.max(abs(d), axis=1)
    return d / scale[:, None], h * scale[:, None], float(condition)


def fit_phases(w, slots, ridge, initial=None, max_iterations=140, groups=None):
    """Fit unit-modulus diagonal masks by real-variable projection.

    For fixed phases each anti-diagonal pump vector is its own regularized
    linear least-squares problem. At its minimizer, differentiation with
    respect to the phases requires only the partial derivative of the residual.
    """
    y, known = stagger(w)
    n = len(w)
    if not 0 < slots <= n // 2 or ridge <= 0:
        raise ValueError("Require 1 ≤ slots ≤ N/2 and positive ridge penalty.")
    bands = n if groups is None else groups
    if bands <= 0 or n % bands:
        raise ValueError("Use a phase group count dividing the number of input teeth.")
    rates = (np.arange(slots) + 0.5) * n / (2 * slots)
    base = 2 * np.pi * np.outer(np.arange(n) / n, rates)
    if initial is None:
        initial = base if bands == n else np.zeros((bands, slots))

    def expand(par):
        value = par.reshape(bands, slots)
        return value if bands == n else base + np.repeat(value, n // bands, axis=0)

    eye = np.eye(2 * slots)
    intervals = [slice(max(0, j + 1 - n), min(n, j + 1)) for j in range(len(y))]

    def solve(theta):
        angle = expand(theta)
        v = np.concatenate([np.cos(angle), np.sin(angle)], axis=1)
        sums = np.cumsum(v[:, :, None] * v[:, None, :], axis=0)
        rhs = y @ v
        u = np.empty((len(y), 2 * slots))
        for s, span in enumerate(intervals):
            gram = sums[span.stop - 1] - (sums[span.start - 1] if span.start else 0)
            u[s] = linalg.solve(gram + ridge * eye, rhs[s], assume_a="pos", check_finite=False)
        error = (u @ v.T - y) * known
        deriv = error.T @ u
        grad = 2 * (-deriv[:, :slots] * v[:, slots:] + deriv[:, slots:] * v[:, :slots])
        if bands < n:
            grad = grad.reshape(bands, n // bands, slots).sum(axis=1)
        return np.sum(error**2) + ridge * np.sum(u**2), grad.ravel(), u

    fit = optimize.minimize(
        lambda a: solve(a)[:2],
        initial.ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iterations, "ftol": 1e-10, "maxcor": 12},
    )
    theta = fit.x.reshape(bands, slots)
    u = solve(fit.x)[2]
    # Re[(u1-iu2)(cos(theta)+i sin(theta))]=u1 cos(theta)+u2 sin(theta).
    return np.exp(1j * expand(theta)).T, (u[:, :slots] - 1j * u[:, slots:]).T, theta, int(fit.nit)


def basis_audit(w, d, h, check_convolution=True):
    n = len(w)
    ii, cc = np.indices(w.shape)
    measured = np.sum(h[:, ii + cc] * d[:, None, :], axis=0).real
    if check_convolution:
        # Use full optical convolution for arbitrary masks. The half-Fourier
        # basis_transfer helper assumes a geometric ramp in its final slot.
        incident = np.eye(n)[:, ::-1]
        length = 1 << (3 * n - 3).bit_length()
        out = np.zeros((length, n), complex)
        captured = generated = 0.0
        for dm, hm in zip(d, h):
            spectrum = np.fft.fft(incident * dm[:, None], n=length, axis=1)
            raw = np.fft.ifft(spectrum * np.fft.fft(hm, n=length), axis=1).T
            out += raw
            captured += np.sum(abs(raw[n - 1 : 2 * n - 1]) ** 2)
            generated += np.sum(abs(raw[: 3 * n - 2]) ** 2)
        optical = out[n - 1 : 2 * n - 1].real
        tol = 1e-11 * max(1, np.max(abs(h)))
        np.testing.assert_allclose(measured, optical, atol=tol, rtol=1e-9)
    pnorm = np.linalg.norm(h, axis=1)
    target = np.linalg.norm(w) ** 2
    error = np.linalg.norm(measured - w) / sqrt(target)
    ratio = len(h) * (pnorm @ pnorm) / target
    result = dict(
        visits=len(h),
        ideal_relative_error=float(error),
        total_pump_norm_squared=float(pnorm @ pnorm),
        common_gain_pump_ratio=float(ratio),
        optimized_visit_gain_pump_ratio=float(np.sum(pnorm) ** 2 / target),
        max_pump_coefficient=float(np.max(abs(h))),
        mean_data_mask_power=float(np.mean(abs(d) ** 2)),
        fresh_mask_phase_settings=int(len(d) * n),
        additional_fj_mac_at_60fj_setting=60 * len(d) / n,
    )
    if check_convolution:
        result["inband_fraction"] = float(captured / generated)
    if error < 0.10:
        # Fixed incident unit-tooth brightness before the mask. Assign remaining
        # ideal mean-square error budget to strong-LO shot noise, at equal gain.
        result["pump_ratio_at_equal_ten_percent_total"] = float(ratio * 0.01 / (0.01 - error**2))
    return result


def source_screen(pumps, error, mask_loss_db, slope_ratio=4.0):
    """Lower screen on the isolated pump and two native carrier sources.

    Arbitrary ordering of mask visits, strong LO and unit-efficiency charge
    summation are assumed. Dynamic writer/LO energy and schedule stay outside
    this three-source screen. Data and pump energies are optimized together.
    """
    slots = len(pumps)
    n = (pumps.shape[1] + 1) // 2
    read_variance = 0.10**2 - error**2
    if read_variance <= 0:
        return None
    norms = np.sort(np.linalg.norm(pumps, axis=1))[::-1]
    # pJ per unit photon emitted per tooth. 1540 nm, two native sources,
    # signed ±3 carrier range, 40% laser and 80% output transmission.
    photon_pj = 6.62607015e-34 * 299792458 / (1540e-9) * 1e12
    carrier = 2 * n * photon_pj * 9 / (0.4 * 0.8)
    best = None
    for branches in range(1, slots + 1):
        depth = np.arange(slots) // branches
        transmission = 0.85 / branches * 10 ** (-(0.2 * depth + mask_loss_db * (depth + 1)) / 10)
        # Bounds use optimal slot gain allocation. Each visit is allowed a
        # fixed calibrated charge weight. Largest norms meet freshest data.
        pump = np.sum(norms / np.sqrt(transmission)) ** 2 / (
            4 * read_variance * 0.8 * 0.008 * slope_ratio * 0.25
        )
        brightness = sqrt(pump / carrier)
        fj_mac = 2 * sqrt(carrier * pump) * 1000 / n**2
        if best is None or fj_mac < best["three_source_fj_mac"]:
            best = dict(
                three_source_fj_mac=float(fj_mac), copies=branches, port_photons=float(brightness)
            )
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seed", type=int, default=31951)
    ap.add_argument("--matrices", type=int, default=1)
    ap.add_argument("--slots", type=int, nargs="+", default=[32, 40])
    ap.add_argument("--ridges", type=float, nargs="+", default=[3.0, 1.0, 0.3])
    ap.add_argument("--iterations", type=int, default=140)
    ap.add_argument(
        "--phase-groups",
        type=int,
        help="Number of matrix-dependent contiguous phase bands, overlaid on known per-slot spectral ramps.",
    )
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    import sys

    out = args.output.open("x") if args.output else sys.stdout
    for i in range(args.matrices):
        seed = args.seed + i
        rng = np.random.default_rng(seed)
        w = rng.normal(size=(args.size, args.size))
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        d, h = compile_slots(w)
        baseline = basis_audit(w, d, h)
        baseline.update(
            fresh_mask_phase_settings=0,
            additional_fj_mac_at_60fj_setting=0.0,
            fourfold_source_screen={0.0: source_screen(h, baseline["ideal_relative_error"], 0.0)},
        )
        assert abs(baseline["common_gain_pump_ratio"] - 1) < 1e-9
        print(
            json.dumps(dict(method="fixed Fourier", matrix_seed=seed, **baseline)),
            file=out,
            flush=True,
        )
        d, h, condition = completed_program(w)
        print(
            json.dumps(
                dict(
                    method="generic completion",
                    matrix_seed=seed,
                    condition=condition,
                    **basis_audit(w, d, h),
                )
            ),
            file=out,
            flush=True,
        )
        for k in args.slots:
            theta = None
            for lam in args.ridges:
                d, h, theta, nit = fit_phases(
                    w,
                    k,
                    lam,
                    initial=theta,
                    max_iterations=args.iterations,
                    groups=args.phase_groups,
                )
                stats = basis_audit(w, d, h)
                if args.phase_groups is not None:
                    stats.update(
                        phase_groups=args.phase_groups,
                        fresh_mask_phase_settings=k * args.phase_groups,
                        additional_fj_mac_at_60fj_setting=60 * k * args.phase_groups / len(w) ** 2,
                    )
                screens = {
                    loss: source_screen(h, stats["ideal_relative_error"], loss)
                    for loss in (0.0, 0.2, 0.5, 1.2)
                }
                print(
                    json.dumps(
                        dict(
                            method="fitted phases",
                            matrix_seed=seed,
                            ridge=lam,
                            iterations=nit,
                            fourfold_source_screen=screens,
                            **stats,
                        )
                    ),
                    file=out,
                    flush=True,
                )
    if args.output:
        out.close()


if __name__ == "__main__":
    main()
