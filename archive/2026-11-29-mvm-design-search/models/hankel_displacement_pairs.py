"""Compile a signed matrix to a sum of full-output Hankel pairs and audit its optical sum."""

import argparse
from math import sqrt

import numpy as np


def compile_pairs(target, max_rank=None):
    """Return (left taps, right taps) per branch, plus the numerical displacement rank.

    Left and right mean H(left) @ H(right). max_rank truncates the displacement
    SVD before compilation. A diagonal-average Toeplitz term completes the sum.
    """
    w = np.asarray(target, dtype=np.result_type(np.asarray(target).dtype, np.float64))
    if w.ndim != 2 or not w.size or w.shape[0] != w.shape[1] or not np.isfinite(w).all():
        raise ValueError("A finite, nonempty square matrix is required.")
    if max_rank is not None and (not isinstance(max_rank, (int, np.integer)) or max_rank < 0):
        raise ValueError("The optional displacement rank must be a nonnegative integer.")
    n = len(w)
    ij = np.add.outer(np.arange(n), np.arange(n))
    difference = w[1:, 1:] - w[:-1, :-1]
    left, singular, right = np.linalg.svd(difference, full_matrices=False)
    tolerance = n * np.finfo(w.real.dtype).eps * np.linalg.norm(w)
    rank = int(np.sum(singular > tolerance))
    count = rank if max_rank is None else min(rank, max_rank)
    remainder = w.copy()
    pairs = []
    for k in range(0, count, 2):
        a, b = np.zeros((2, 2*n-1), dtype=w.dtype)
        # Delta(H(a)H(b)) is the high-end outer product minus the low-end one.
        scale = sqrt(singular[k])
        a[n:], b[n:] = scale*left[:, k], scale*right[k]
        if k + 1 < count:
            scale = sqrt(singular[k+1])
            a[:n-1], b[:n-1] = -scale*left[:, k+1], scale*right[k+1]
        pairs.append((a, b))
        remainder -= a[ij] @ b[ij]

    # Project the remainder onto the constant-diagonal matrices. In the
    # exact-rank case all entries on each diagonal already agree.
    # H(a)J[i,j] = a[i-j+n-1], where J is the frequency reversal.
    a = np.array([np.mean(np.diagonal(remainder, offset=-k)) for k in range(1-n, n)])
    if np.linalg.norm(a[ij]) > tolerance:
        reversal = np.zeros_like(a)
        reversal[n-1] = 1
        pairs.append((a, reversal))
    return pairs, rank


def audit(w, max_rank=None):
    """Test every matrix entry and compute two passive-combiner diagnostics."""
    w = np.asarray(w, dtype=np.result_type(np.asarray(w).dtype, np.float64))
    n = len(w)
    ij = np.add.outer(np.arange(n), np.arange(n))
    pairs, rank = compile_pairs(w, max_rank)
    actual = np.zeros_like(w)
    branch_energy = 0.
    tap_cost = 0.
    for a, b in pairs:
        term = a[ij] @ b[ij]
        actual += term
        branch_energy += np.linalg.norm(term)**2
        tap_cost += np.linalg.norm(a)*np.linalg.norm(b)
    norm = np.linalg.norm(w)
    error = np.linalg.norm(w-actual) / norm if norm else np.linalg.norm(actual)
    # Ratio of mean energies for isotropic input, given the computed raw
    # partial fields, an ideal equal-weight combiner and an empty loss port.
    capture = (np.linalg.norm(actual)**2 / (len(pairs)*branch_energy)
               if branch_energy else 0.)
    return rank, len(pairs), error, capture, tap_cost


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--matrix", help="also compile a supplied real or complex square .npy matrix")
    args = parser.parse_args()
    if args.size < 3:
        parser.error("Use size at least three for the displacement-rank-two example.")
    n = args.size
    rng = np.random.default_rng(271828)
    q, r = np.linalg.qr(rng.normal(size=(n, n)))
    orthogonal = q * np.sign(np.diag(r))
    ij = np.add.outer(np.arange(n), np.arange(n))
    toeplitz = rng.normal(size=2*n-1)[ij][:, ::-1]
    a, b = rng.normal(size=(2, 2*n-1))
    structured = a[ij] @ b[ij] / sqrt(n) + toeplitz
    cases = [("Toeplitz", toeplitz), ("Hankel pair plus Toeplitz", structured),
             ("dense orthogonal", orthogonal), ("diagonal ramp", np.diag(np.arange(n, dtype=float)))]
    if args.matrix:
        cases.append(("supplied", np.load(args.matrix, allow_pickle=False)))
    print("Target, interior displacement rank, pairs, relative matrix error,"
          " equal-combiner in-band capture, tap-norm cost (unit RMS gain target)")
    for label, matrix in cases:
        matrix = np.asarray(matrix, dtype=np.result_type(matrix.dtype, np.float64))
        norm = np.linalg.norm(matrix)
        if norm:
            matrix = matrix * (sqrt(len(matrix))/norm)
        rank, branches, error, capture, cost = audit(matrix)
        assert error < 1e-10
        print(f"{label}: {rank}, {branches}, {error:.2e}, {capture:.4%}, {cost:.3f}")
    for rank_limit in (4, 16, 64):
        if rank_limit < n-1:
            _, branches, error, _, _ = audit(orthogonal, rank_limit)
            print(f"dense orthogonal, {rank_limit} displacement terms: {branches} pairs, "
                  f"{error:.2%} matrix error")


if __name__ == "__main__":
    main()
