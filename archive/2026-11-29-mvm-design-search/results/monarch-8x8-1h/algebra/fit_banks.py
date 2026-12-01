"""Fit arbitrary free 8×8 local blocks in fixed nine-class AWGR stack.

This is an empirical structured approximation sweep. An optimized fit alone
does not prove arbitrary-matrix coverage. All fits use the full matrix in the
objective and replay the physically routed response outside the optimizer.
"""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import minimize

from verify import archive, targets, relerr, sensitivity


def groups_for(length):
    ix = np.arange(64)
    base = archive.parallel_classes(ix // 8, ix % 8)
    groups = (base * ((length + 8) // 9))[:length]
    ordered = [np.stack([np.flatnonzero(g == j) for j in range(8)]) for g in groups]
    rows = np.array([np.broadcast_to(s[:, :, None], (8, 8, 8)) for s in ordered])
    cols = np.array([np.broadcast_to(s[:, None, :], (8, 8, 8)) for s in ordered])
    oo = np.argsort(np.argsort(groups[-1], kind="stable"))
    return groups, rows, cols, oo


def fit(w, length, seed, initial, maxiter):
    groups, rows, cols, oo = groups_for(length)
    target = w[oo]
    ss = np.sum(w * w)
    rng = np.random.default_rng(seed)
    if initial == "identity":
        q = np.tile(np.eye(8), (length, 8, 1, 1))
    elif initial == "orthogonal":
        q = np.linalg.qr(rng.normal(size=(length, 8, 8, 8)))[0]
    else:
        raise ValueError(initial)
    axis = np.arange(length)[:, None, None, None]

    def factors(p):
        f = np.zeros((length, 64, 64))
        f[axis, rows, cols] = p.reshape(q.shape)
        return f

    def obj(p):
        f = factors(p)
        prefix = [np.eye(64)]
        for h in f:
            prefix.append(h @ prefix[-1])
        residual = prefix[-1] - target
        gx = np.empty(q.shape)
        back = residual
        for k in reversed(range(length)):
            d = back @ prefix[k].T
            gx[k] = d[rows[k], cols[k]]
            back = f[k].T @ back
        return float(0.5 * np.sum(residual * residual) / ss), gx.ravel() / ss

    t = time.monotonic()
    result = minimize(
        obj,
        q.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={
            "maxiter": maxiter,
            "maxcor": 12,
            "ftol": 1e-15,
            "gtol": 2e-10,
            "maxls": 30,
        },
    )
    f = factors(result.x)
    matrix = archive.physical_product(f, groups, np.arange(64), oo)
    return dict(
        depth=length,
        seed=seed,
        initial=initial,
        max_iterations=maxiter,
        iterations=int(result.nit),
        evals=int(result.nfev),
        seconds=time.monotonic() - t,
        gradient_inf=float(abs(result.jac).max()),
        dense_basis_error=relerr(matrix, w),
        objective_square_rms=float(np.sqrt(2 * result.fun)),
        stopped=str(result.message),
        **sensitivity(target, f)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="5,7,8,9,10,12")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--matrices", default="dense,orthogonal")
    ap.add_argument("--inits", default="identity,orthogonal")
    ap.add_argument("--its", type=int, default=800)
    ap.add_argument("--out", required=True, type=Path)
    cmd = ap.parse_args()
    with cmd.out.open("w") as f:
        for jitter in range(cmd.seeds):
            seed = 84219 + jitter
            ws = targets(seed)
            for depth in map(int, cmd.depths.split(",")):
                for label in cmd.matrices.split(","):
                    for ini in cmd.inits.split(","):
                        r = fit(ws[label], depth, seed, ini, cmd.its)
                        f.write(json.dumps(dict(matrix=label, **r)) + "\n")
                        f.flush()


if __name__ == "__main__":
    main()
