"""Direct high-pump DFG mean-field operator and iterative native-field compiler.

Each folded lane carries a delayed data field and an undelayed idler field in
orthogonal modes. Uncollected sidebands keep propagating until native extraction.
The coherent terminal output is divided by sqrt(branches), like the input fanout.
The calculation uses a periodic comb envelope, no packet edges, no pump depletion,
flat phase matching, matched group velocities and no vacuum or classical noise.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def masks(matrix):
    n = len(matrix)
    row, col = np.indices((n, n))
    spectrum = np.zeros((2*n-1, n), complex)
    spectrum[row+col, col] = matrix
    return np.fft.ifft(spectrum, axis=1).T


def propagate(program, branches, gain_db, loss_a_db, loss_b_db, upsample=4):
    n = len(program)
    depth = n // branches
    grid = n * upsample
    assert n % branches == 0 and upsample >= 2
    gain = 10**(gain_db/20)
    transmit_a, transmit_b = 10**(-np.array([loss_a_db, loss_b_db])/20)
    pump = masks(program)
    time = np.arange(depth)
    # The first interaction follows the fanout, the last precedes native extraction.
    preemphasis = branches/(gain*transmit_a**time*transmit_b**(depth-1-time))
    pump *= np.tile(preemphasis, branches)[:, None]
    basis = np.exp(2j*np.pi*np.arange(n)[:,None]*np.arange(grid)/grid)/np.sqrt(branches)
    native = np.zeros_like(basis)
    peak = 0.
    for branch in range(branches):
        a = np.roll(basis, -branch*depth*upsample, axis=1)
        b = np.zeros_like(a)
        for visit in range(depth):
            z = np.fft.ifft(pump[branch*depth+visit], n=grid)*grid
            angle = abs(z)
            peak = max(peak, float(angle.max()))
            sinhc = np.ones_like(angle)
            np.divide(np.sinh(angle), angle, out=sinhc, where=angle>0)
            co = np.cosh(angle)
            si = z*sinhc
            a, b = co*a + si*b.conj(), co*b + si*a.conj()
            if visit+1 < depth:
                a = transmit_a*np.roll(a, -upsample, axis=1)
                b *= transmit_b
        native += b/np.sqrt(branches)
    output = np.fft.fft(native, axis=1).T * (gain/grid)
    return output, dict(pump_sum_abs_squared=float(np.sum(abs(pump)**2)),
                        peak_squeezing_angle=peak)


def weight(n, seed, profile):
    rng = np.random.default_rng(seed)
    if profile == 'orthogonal':
        return np.linalg.qr(rng.normal(size=(n,n)))[0]
    if profile == 'identity':
        return np.eye(n)
    if profile == 'coherent':
        return np.ones((n,n))/np.sqrt(n)
    w = rng.normal(size=(n,n))
    return w/np.linalg.norm(w, axis=1, keepdims=True)


def optimize(n, seed, profile, branches, gain_db, loss_a, loss_b, iterations, upsample):
    w = weight(n, seed, profile)
    prog = w.astype(complex)
    history = []
    rng = np.random.default_rng(seed+1)
    x = rng.choice([-1.,1.], size=(n,16))
    target = w@x
    for step in range(iterations+1):
        output, stats = propagate(prog, branches, gain_db, loss_a, loss_b, upsample)
        native = output[:n]
        residual = w-native
        error = np.linalg.norm(residual)/np.linalg.norm(w)
        history.append(dict(iteration=step, relative_operator_error=float(error),
                relative_probe_error=float(np.linalg.norm(native@x-target)/max(np.linalg.norm(target),1e-20)),
                out_of_band_to_native_power=float(np.sum(abs(output[n:])**2)/np.sum(abs(native)**2)),
                **stats))
        if error < 1.e-8 or error > 0.4 or step == iterations:
            break
        # Leading-order map is the identity in desired matrix coordinates.
        prog += residual
    return dict(n=n, seed=seed, profile=profile, branches=branches, depth=n//branches,
            gain_db=gain_db, data_loss_db=loss_a, idler_loss_db=loss_b,
            temporal_samples=n*upsample, history=history)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--extended', action='store_true')
    ap.add_argument('--output', default='base.jsonl')
    args = ap.parse_args()
    out = Path(__file__).parent / args.output
    with out.open('w') as f:
        if args.extended:
            cases = ((64,s,p,b,g,.35,.35,4,4)
                for s in (101,36117) for p in ('dense','identity','orthogonal','coherent')
                for b in (2,4) for g in (14,18,22,26))
        else:
            cases = ((64,s,'dense',b,g,.35,.35,4,4)
                for s in (101,36117) for b in (1,2,4,8) for g in (18,22,26))
        for case in cases:
            f.write(json.dumps(optimize(*case), allow_nan=False)+'\n')
            f.flush()
