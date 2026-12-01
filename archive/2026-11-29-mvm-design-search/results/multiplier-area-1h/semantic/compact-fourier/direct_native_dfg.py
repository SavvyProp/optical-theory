"""Verify the frequency plan and weak-field, two-branch native DFG Fourier sum.

No assumption about the native parametric coupling per delivered joule is used.
"""
import json
from pathlib import Path

import numpy as np


def compile_masks(weight):
    n = len(weight)
    rows, cols = np.indices(weight.shape)
    antidiagonals = np.zeros((2*n-1, n), dtype=complex)
    antidiagonals[rows+cols, cols] = weight
    return np.fft.ifft(antidiagonals, axis=1).T


def apply_masks(masks, vectors):
    # Physical weak interaction in the time domain: pump times conjugate signal.
    # Each branch delay offsets the data by its assigned Fourier order. Assume
    # isolated periodic packets, fully aligned carriers and flat phase matching.
    n = masks.shape[0]
    samples = 4*n
    result = np.zeros_like(vectors, dtype=complex)
    for orders in np.array_split(np.arange(n), 2):
        branch = np.zeros_like(result)
        for order in orders:
            phase = np.exp(2j*np.pi*order*np.arange(n)/n)
            data = np.fft.ifft(vectors*phase, n=samples)*samples
            pump = np.fft.ifft(masks[order], n=samples)*samples
            df = np.fft.fft(pump*data.conj(), axis=-1)/samples
            branch += df[:, :n]
        result += branch
    return result


def check(n, seed):
    rng = np.random.default_rng(seed)
    weights = rng.normal(size=(2,n,n))
    weights /= np.linalg.norm(weights, axis=2, keepdims=True)
    basis = np.eye(n)
    # Complex probes explicitly check the conjugation convention.
    complex_probes = rng.normal(size=(3,n)) + 1j*rng.normal(size=(3,n))
    checks = []
    for weight in weights:
        masks = compile_masks(weight)
        recovered = apply_masks(masks, basis).T
        quadrature = apply_masks(masks, complex_probes)
        np.testing.assert_allclose(recovered, weight, atol=2e-13, rtol=0.)
        np.testing.assert_allclose(quadrature, complex_probes.conj() @ weight.T, atol=2e-12, rtol=0.)
        np.testing.assert_allclose(np.sum(abs(masks)**2), np.sum(abs(weight)**2)/n)
        checks.append(float(np.max(abs(weight-recovered))))
    cascaded = apply_masks(compile_masks(weights[1]), apply_masks(compile_masks(weights[0]), basis)).T
    np.testing.assert_allclose(cascaded, weights[1]@weights[0], atol=2e-13, rtol=0.)
    return dict(width=n, seed=seed, single_stage_max_basis_field_error=checks,
                cascade_max_basis_field_error=float(np.max(abs(cascaded-weights[1]@weights[0]))),
                basis_entries_per_matrix=n*n, input_output_pitch_ghz=25,
                pump_teeth_per_visit=2*n-1, pump_span_thz=(2*n-2)*.025,
                branch_guide_count=2, visits_per_branch=n//2)


if __name__=='__main__':
    n=64
    record=dict(
        scope='Post-campaign ideal weak-field calculation. Two single-band branches, normalized scalar gain. Only nominal native teeth are collected. Polarization separation and broadband phase matching assumed. Excludes depletion, parasitic modes, packet edges, pump reuse losses, filters, electrical cost, output restoration and spontaneous noise.',
        samples=[check(n,seed) for seed in (101,36117)],
        archived_calendar_lower_bound=dict(
            assumption='Existing 40 ps packet, 40/N ps differential slip, 12 ps settling and at least one unused clearing slot. Necessary period for 32 visits under the existing scheduling rule.',
            issue_period_ps_at_least=(n//2+1)*(40+(n//2-1)*40/n+12)))
    Path(__file__).with_suffix('.json').write_text(json.dumps(record,indent=2)+'\n')
