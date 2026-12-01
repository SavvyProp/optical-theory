"""Compare exact and structured native-block maps. All numbers use real fields.

Run with the project scientific Python and OPENBLAS_NUM_THREADS=1.
Results include basis-matrix reconstruction, not just sampled vectors.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag, cossin, hadamard

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "archive_monarch", ROOT / "archive/2026-11-25-mvm/notes/monarch_depth_bounds.py"
)
archive = importlib.util.module_from_spec(spec)
spec.loader.exec_module(archive)


def relerr(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def matprod(order):
    out = np.eye(len(order[0]))
    for factor in order:
        out = factor @ out
    return out


def basis_rotate_input(w, width):
    """Native q=p+P*j. Packet p advances one lane each pass.

    The loop uses actual slot updates on native basis vectors. Stores tile maps
    arranged by (pass, output lane) to report their norms and pump energies.
    """
    n = len(w)
    ports = n // width
    assert n == ports * width
    pupil = np.arange(n).reshape(width, ports).T
    output = np.arange(n).reshape(ports, width)
    packets = np.eye(n)[pupil]
    accum = np.zeros((ports, width, n))
    tiles = []
    for t in range(ports):
        stage = []
        for i in range(ports):
            p = (i - t) % ports
            tile = w[np.ix_(output[i], pupil[p])]
            accum[i] += tile @ packets[i]
            stage.append(tile)
        tiles.append(stage)
        packets = np.roll(packets, 1, axis=0)
    return accum.reshape(n, n), np.asarray(tiles)


def basis_rotate_output(w, width, use_awgr=True):
    """Alternative when each rail uses common native local frequencies."""
    n = len(w)
    ports = n // width
    x = np.eye(n).reshape(ports, width, n)
    output = np.zeros_like(x)
    teeth = np.arange(width)
    for t in range(ports):
        z = np.zeros_like(x)
        for i in range(ports):
            queue = (i + teeth) % ports if use_awgr else np.full(width, i)
            final = (queue + ports - 1 - t) % ports
            tile = w[final * width + teeth, i * width : (i + 1) * width]
            z[queue, teeth] = tile @ x[i]
        output = np.roll(output, 1, axis=0) + z
    return output.reshape(n, n)


def singular_blocks(w, b):
    """Eight rank-one block maps. Build and route every A/B for each term.

    The block column i refers to native q=i+p*j. Native row label s is the
    output band s*b+k. The cyclic AWGR places the s,i route at tooth (s-i)%p.
    """
    p = len(w) // b
    assert p == b
    native = np.arange(p * b).reshape(b, p).T
    uv = {}
    for s in range(p):
        for i in range(p):
            uv[s, i] = np.linalg.svd(
                w[s * b : (s + 1) * b, native[i]], full_matrices=False
            )
    cumulative = np.zeros_like(w)
    rels, costs = [], []
    for term in range(b):
        a, f = np.zeros((p, b, b)), np.zeros((p, b, b))
        for s in range(p):
            for i in range(p):
                u, sv, vh = uv[s, i]
                k = (s - i) % p
                weight = np.sqrt(sv[term])
                a[i, k, :] = weight * vh[term, :]
                f[s, :, k] = weight * u[:, term]
        mid = a @ np.eye(p * b)[native]
        routed = np.empty_like(mid)
        groups, teeth = np.indices((p, b))
        routed[(groups + teeth) % p, teeth] = mid
        cumulative += (f @ routed).reshape(w.shape)
        rels.append(relerr(cumulative, w))
        costs.append(float(np.sum(a * a) + np.sum(f * f)))
    return rels, costs


def complete_pivot(w):
    """R,C permutations and LDU valid with zero pivots at the trailing rank."""
    n = len(w)
    residual = w.copy()
    lower, upper = np.eye(n), np.eye(n)
    rows, cols = np.arange(n), np.arange(n)
    pivots = np.zeros(n)
    threshold = np.max(np.abs(w)) * n * np.finfo(float).eps
    for k in range(n):
        rr, cc = np.unravel_index(np.argmax(np.abs(residual[k:, k:])), (n - k, n - k))
        rr, cc = rr + k, cc + k
        if abs(residual[rr, cc]) <= threshold:
            break
        residual[[k, rr]] = residual[[rr, k]]
        residual[:, [k, cc]] = residual[:, [cc, k]]
        lower[[k, rr], :k] = lower[[rr, k], :k]
        upper[:k, [k, cc]] = upper[:k, [cc, k]]
        rows[[k, rr]] = rows[[rr, k]]
        cols[[k, cc]] = cols[[cc, k]]
        pivots[k] = residual[k, k]
        lower[k + 1 :, k] = residual[k + 1 :, k] / pivots[k]
        upper[k, k + 1 :] = residual[k, k + 1 :] / pivots[k]
        residual[k + 1 :, k + 1 :] -= np.outer(lower[k + 1 :, k], residual[k, k + 1 :])
    if relerr((lower * pivots) @ upper, w[np.ix_(rows, cols)]) > 3e-12:
        raise ValueError("complete-pivot baseline exceeded tolerance")
    return rows, cols, lower, pivots, upper


def archived_factors(w):
    n, b = len(w), 8
    assert n == b * b
    rows, cols, lower, pivots, upper = complete_pivot(w)
    first, last = cols // b, rows // b
    middle = archive.middle_partition(first, last)
    ug = archive.parallel_classes(first, middle)
    lg = archive.parallel_classes(middle, last)
    a = archive.triangular_factors(upper, ug, True)
    c = archive.triangular_factors(lower, lg, False)
    factors = a[:-1] + [(c[0] * pivots) @ a[-1]] + c[1:]
    groups = ug + lg[1:]
    actual = archive.physical_product(factors, groups, cols, rows)
    return factors, actual


def orthogonal_factors(w, b):
    """Recursive real CSD with alternating row- and column-partition banks."""
    n = len(w)
    if n == b:
        return [w]
    h = n // 2
    (u1, u2), theta, (v1, v2) = cossin(w, p=h, q=h, separate=True)
    c, s = np.diag(np.cos(theta)), np.diag(np.sin(theta))
    center = np.block([[c, -s], [s, c]])
    right = [
        block_diag(a, f)
        for a, f in zip(orthogonal_factors(v1, b), orthogonal_factors(v2, b))
    ]
    left = [
        block_diag(a, f)
        for a, f in zip(orthogonal_factors(u1, b), orthogonal_factors(u2, b))
    ]
    return right + [center] + left


def orthogonal_svd(w):
    n, b = len(w), 8
    assert n == b * b
    u, d, vh = np.linalg.svd(w)
    r, l = orthogonal_factors(vh, b), orthogonal_factors(u, b)
    factors = r[:-1] + [(l[0] * d) @ r[-1]] + l[1:]
    groups = [
        np.arange(n) // b if k % 2 == 0 else np.arange(n) % b
        for k in range(len(factors))
    ]
    identity = np.arange(n)
    actual = archive.physical_product(factors, groups, identity, identity)
    return factors, actual


def sensitivity(w, factors):
    """First-order i.i.d. per-coefficient relative field errors on active entries.

    Averaging over iid input coordinates is equivalent to Frobenius energy.
    The derivative of the product for F[k][i,j] is an outer product. This
    excludes additive ASE, a common guide phase drift and optical load physics.
    """
    n = len(w)
    suffix_col_norms = []
    suffix = np.eye(n)
    for f in reversed(factors):
        suffix_col_norms.append(np.sum(suffix * suffix, axis=0))
        suffix = suffix @ f
    prefix = np.eye(n)
    variances, peaks = [], []
    for f, cc in zip(factors, reversed(suffix_col_norms)):
        rownorm = np.sum(prefix * prefix, axis=1)
        variances.append(float(cc @ (f * f) @ rownorm))
        prefix = f @ prefix
        peaks.append(float(np.max(np.linalg.norm(prefix, axis=1))))
    return {
        "iid_entry_relative_noise_kappa": float(
            np.sqrt(sum(variances)) / np.linalg.norm(w)
        ),
        "peak_intermediate_row_rms_for_white_input": max(peaks),
        "sum_factor_norm_sq": float(sum(np.sum(f * f) for f in factors)),
    }


def targets(seed, b=8):
    n = b * b
    rng = np.random.default_rng(seed)
    gauss = rng.normal(size=(n, n))
    dense = gauss / np.linalg.norm(gauss, axis=1)[:, None]
    orth = np.linalg.qr(rng.normal(size=(n, n)))[0]
    low = rng.normal(size=(n, n // 2)) @ rng.normal(size=(n // 2, n))
    low /= np.linalg.norm(low, axis=1)[:, None]
    uniform = np.ones((n, n)) / np.sqrt(n)
    # Every (output band,input rail) block is a scaled orthogonal map.
    witness = np.kron(hadamard(b) / np.sqrt(b), np.eye(b))
    native = np.arange(n).reshape(b, b).T.ravel()
    witness = witness[:, np.argsort(native)]
    perm = np.eye(n)[rng.permutation(n)] * rng.choice([-1.0, 1.0], size=(n, 1))
    return dict(
        dense=dense,
        orthogonal=orth,
        rank_half=low,
        all_positive=uniform,
        hard_rank_witness=witness,
        signed_permutation=perm,
    )


def trial(w, b, products):
    result, tiles = basis_rotate_input(w, b)
    r, c = singular_blocks(w, b)
    sq = np.sum(tiles * tiles, axis=(-1, -2))
    out = {
        "native_rotating_input_basis_error": relerr(result, w),
        "rotating_output_awgr_basis_error": relerr(basis_rotate_output(w, b), w),
        "rotating_output_direct_basis_error": relerr(
            basis_rotate_output(w, b, False), w
        ),
        "block_svd_relative_errors_1_through_8": r,
        "block_svd_sum_factor_norm_sq": sum(c),
        "raw_weight_norm_sq": float(np.linalg.norm(w) ** 2),
        "tile_weight_energy_max_over_mean": float(sq.max() / sq.mean()),
        "largest_tile_spectral_norm": float(
            np.linalg.svd(tiles, compute_uv=False).max()
        ),
        "max_input_vector_infinity_to_output_infinity_gain": float(
            np.max(np.sum(np.abs(w), axis=1))
        ),
    }
    if products:
        for label, procedure in [
            ("triangular_17", archived_factors),
            ("csd_svd_29", orthogonal_svd),
        ]:
            factors, actual = procedure(w)
            out[label] = {
                "banks": len(factors),
                "basis_error": relerr(actual, w),
                **sensitivity(w, factors),
            }
    return out


def resize_check():
    rng = np.random.default_rng(20917)
    out = []
    for n, b in [(32, 4), (32, 8), (64, 8), (128, 8), (256, 8), (64, 4), (64, 16)]:
        p = n // b
        w = rng.normal(size=(n, n))
        actual, _ = basis_rotate_input(w, b)
        out.append(
            {
                "n": n,
                "b": b,
                "p": p,
                "native_basis_error": relerr(actual, w),
                "weighted_tile_visits": p * p,
                "parallel_slot_count_at_p_tiles": p,
            }
        )
    return out


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--seeds", type=int, default=20)
    arg.add_argument("--products-seeds", type=int, default=6)
    arg.add_argument("--output", type=Path, required=True)
    args = arg.parse_args()
    rows = []
    for k in range(args.seeds):
        seed = 48193 + k
        for label, w in targets(seed).items():
            if k and label in {"hard_rank_witness", "all_positive"}:
                continue
            rows.append(
                {"seed": seed, "matrix": label, **trial(w, 8, k < args.products_seeds)}
            )
    payload = {
        "seeds": args.seeds,
        "products_seeds": args.products_seeds,
        "rows": rows,
        "resize": resize_check(),
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
