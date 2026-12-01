"""Shared validation matrices, data vectors and field error metrics."""
from math import sqrt

import numpy as np


def dense_case(seed, index, vectors=12, n=128):
    """Independent signed matrix with unit-norm rows and bounded isotropic probes."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(index), int(n)]))
    w = rng.normal(size=(n, n))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    x = rng.uniform(-sqrt(3), sqrt(3), (vectors, n))
    return w, x


def challenge_cases(seed, n=128):
    """Supplied targets with singular, cancelling, sparse and aligned behavior."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-sqrt(3), sqrt(3), (3, n))
    orthogonal, r = np.linalg.qr(rng.normal(size=(n, n)))
    orthogonal *= np.sign(np.diag(r))
    signed_permutation = np.eye(n)[rng.permutation(n)] * rng.choice([-1., 1.], size=n)
    repeated = np.tile(np.ones(n) / sqrt(n), (n, 1))
    repeated[0] = 0.
    repeated[1::2] *= -1
    return {
        "signed_permutation": (signed_permutation, x),
        "orthogonal": (orthogonal, x),
        "singular_repeated_and_zero_rows": (repeated, x),
        "aligned_and_cancelling": (repeated, np.stack((np.ones(n), (-1.)**np.arange(n)))),
    }
