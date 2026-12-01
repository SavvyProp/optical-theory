"""Verify dense witnesses for the exact and approximate masked-Hankel pass bounds."""

import numpy as np

from hankel_fourier_sum import basis_transfer, compile_slots


def exact_witness(n):
    w = np.ones((n, n))
    w[0] = 2
    rows = np.arange(1, n)
    w[rows, n - rows] = 8
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    index = np.arange(n)
    rr, cc = np.nonzero(index[:, None] >= index)
    known = w[rr - cc, cc]
    diagonal = cc == rr
    assert np.ptp(known[diagonal]) == 0 and np.ptp(known[~diagonal]) == 0
    assert known[diagonal][0] != known[~diagonal][0]
    assert np.linalg.matrix_rank(w) == n
    h = np.full(2 * n - 1, w[1, 0])
    h[n] = 8 * w[1, 0]
    rank_one_hankel = h[index[:, None] + index]
    return w, float(np.linalg.norm(w - rank_one_hankel) / np.linalg.norm(w))


def approximate_witness(n):
    if n % 2 or n < 8:
        raise ValueError("Use an even matrix dimension of at least eight.")
    m = n // 2
    eps = 1 / np.sqrt(n)
    scale = np.sqrt(1 + 2 * eps + n * eps**2)
    d = np.arange(m)
    w = np.full((n, n), eps)
    w[n - 2 - 2 * d, d] += 1
    w[n - 1 - 2 * d, m + d] += 1
    w /= scale
    assert np.linalg.matrix_rank(w) == n
    np.testing.assert_allclose(np.linalg.norm(w, axis=1), 1)
    for rows, cols in ((m - 1 + d, d), (n + d, m + d)):
        block = w[rows[:, None] - cols, cols]
        expected = (np.eye(m)[::-1] + eps) / scale
        np.testing.assert_allclose(block, expected)
        np.testing.assert_allclose(
            np.linalg.svd(block, compute_uv=False),
            np.r_[(1 + m * eps) / scale, np.ones(m - 1) / scale],
        )
    return w, scale


def rms_lower_bound(n, slots, scale):
    return np.sqrt(2 * max(0, n // 2 - 2 * slots) / n) / scale


def reconstruction(w):
    masks, programs = compile_slots(w)
    raw, accepted, total = basis_transfer(masks, programs)
    n = len(w)
    error = np.linalg.norm(raw[n - 1 : 2 * n - 1].real - w) / np.linalg.norm(w)
    assert error < 1.0e-10
    return float(error), float(accepted / total)


if __name__ == "__main__":
    n = 128
    exact, one = exact_witness(n)
    w, scale = approximate_witness(n)
    print("Exact witness, Fourier reconstruction RMS and in-band fraction", reconstruction(exact))
    print("One-slot relative field error on the exact witness", one)
    print(
        "Finite-accuracy witness, Fourier reconstruction RMS and in-band fraction",
        reconstruction(w),
    )
    for k in (1, 16, 30, 31, 32):
        print(
            f"{k:2} slots, ideal relative field RMS lower bound {rms_lower_bound(n, k, scale):.8f}"
        )
