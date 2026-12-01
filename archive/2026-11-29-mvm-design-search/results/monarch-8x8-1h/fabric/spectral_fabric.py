"""Native 64-tooth input/output routing and finite-burst screening for the tile bank.

All ideal maps are evaluated on physical carrier indices. Optical matrices in the
calibration study are static, linearized, monochromatic, and complex.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve, svdvals


HERE = Path(__file__).resolve().parent


def verify_addresses(block):
    n = block * block
    seen = set()
    addresses = []
    for lane in range(block):
        for visit in range(block):
            group = (lane - visit) % block
            signal = group + block * np.arange(block)
            idler = block * lane + np.arange(block)
            pump = signal[None, :] + idler[:, None]
            assert len(np.unique(pump)) == n
            positions = {(int(o), int(i)) for o in idler for i in signal}
            assert seen.isdisjoint(positions)
            seen.update(positions)
            addresses.extend(pump.ravel())
    assert seen == {(o, i) for o in range(n) for i in range(n)}
    sparse = block + 1
    dense_labels = np.arange(block)
    sparse_labels = sparse * dense_labels
    assert np.array_equal(dense_labels % block, sparse_labels % block)
    assert len(np.unique(sparse_labels[:, None] + dense_labels)) == n
    return dict(block=block, native_dimension=n, entries=len(seen), tile_calls=n,
                tile_pump_teeth=n, active_tile_span_bins=n,
                entire_bank_union_span_bins=max(addresses) - min(addresses) + 1,
                stride_for_multiplicative_single_router=sparse,
                multiplicative_span_bins=int(sparse_labels[-1] + block))


def finite_burst(block, periods):
    """One isolated rectangular unit-energy tone, ideal frequency-only sorting.

    Periodic brick-wall port allocation integrates mass in the selected comb
    cells. A finite symmetric truncation gives a lower bound on selected power.
    The omitted total sinc² power is less than 2/(pi² * lower_cutoff).
    """
    # Each physical port carries an infinite comb of passbands spaced B channels.
    # Integral of normalized sinc² from 0 to x uses a stable sine integral.
    from scipy.special import sici

    def primitive(x):
        x = np.asarray(x, dtype=float)
        value = sici(2 * np.pi * x)[0] / np.pi
        return value - (1 - np.cos(2 * np.pi * x)) / (2 * np.pi**2 * x)

    cutoff = 16384
    centers = np.arange(-cutoff, cutoff + 1) * block
    selected = np.sum(primitive((centers + .5) * periods)
                      - primitive((centers - .5) * periods))
    missing_bound = 2 / (np.pi**2 * periods * (cutoff * block + .5))
    dft_wrong = (1 - 1 / block**2) / (3 * periods)
    assert periods >= 1
    # Optimal fixed delay for the desired ideal port centers the FIR. This
    # overlap holds for even B and rectangular T ≥ one grid period.
    envelope_overlap = 1 - np.mean(np.abs(np.arange(block) - (block-1)/2)) / (block * periods)
    return dict(periods=periods, fir_wrong_power=dft_wrong,
                fir_wanted_power=1-dft_wrong, fir_native_mode_amplitude=envelope_overlap,
                fir_full_output_unit_gain_rms=np.sqrt(2 - 2 * envelope_overlap),
                brick_wanted_power_lower=selected, brick_omitted_power_upper=missing_bound)


def router_response(block, kind, nominal_xt_db, seed):
    """Synthetic CW responses with constant per-aggressor upper bound.

    Random static phases span distinct candidate devices; no measurements of
    the exact complex response at the working grid are assumed. Responses are
    normalized per frequency to enforce power conservation. Coarse responses are
    interpreted as the reciprocal of a single-input demux.
    """
    n = block**2
    labels = np.arange(n) % block if kind == 'fine' else np.arange(n) // block
    d = (np.arange(block)[:, None] - labels + block//2) % block - block//2
    rng = np.random.default_rng(seed)
    phases = rng.uniform(-np.pi, np.pi, (block, n))
    # Per-port flat leakage is an intentionally severe all-aggressor case.
    levels = np.where(d == 0, 1., 10**(-nominal_xt_db / 20))
    ports = levels * np.exp(1j * np.where(d == 0, 0, phases))
    return ports / np.linalg.norm(ports, axis=0)


def block_systems(block, input_transfer, output_transfer):
    """Map physical pump coefficients to native transfer entries grouped by f_o+f_n."""
    n = block**2
    groups = np.arange(block)
    lanes = np.arange(block)
    for d in range(2*n-1):
        indices = np.arange(max(0, d+1-n), min(n, d+1))
        output_teeth = d - indices
        active = (d - block*lanes[:, None] - groups >= 0) & (d - block*lanes[:, None] - groups < n)
        lane, group = np.where(active)
        # DFG conjugates the signal. The external target is signed-real. Complex
        # pump coefficients compensate the known complex transfer on those real inputs.
        system = (output_transfer[lane[None, :], output_teeth[:, None]]
                  * np.conj(input_transfer[group[None, :], indices[:, None]]))
        assert len(lane) == len(indices)
        yield d, output_teeth, indices, lane, group, system


def calibration_trial(block, in_db, out_db, seed, phase_drift, gain_jitter, perfect_projection=False):
    n = block**2
    input_transfer = router_response(block, 'fine', in_db, seed)
    output_transfer = router_response(block, 'coarse', np.inf if perfect_projection else out_db, seed+1000)
    rng = np.random.default_rng(seed+2000)
    def drift(a):
        return a * np.exp(1j*rng.normal(0, phase_drift, a.shape)) * (1+rng.normal(0, gain_jitter, a.shape))
    drifted = block_systems(block, drift(input_transfer), drift(output_transfer))
    w = rng.normal(size=(n, n)) / np.sqrt(n)
    uncalibrated_error = calibrated_error = drift_error = power = 0.
    max_condition = 1.
    min_sv = np.inf
    for expected, changed in zip(block_systems(block, input_transfer, output_transfer), drifted):
        d, o, x, lane, group, system = expected
        target = w[o, x]
        assign = np.zeros(len(x))
        for i in range(len(x)):
            location = np.flatnonzero((lane == o[i]//block) & (group == x[i]%block))
            assign[location.item()] = target[i]
        singular = svdvals(system)
        max_condition = max(max_condition, singular[0]/singular[-1])
        min_sv = min(min_sv, singular[-1])
        pump = solve(system, target)
        uncalibrated_error += np.linalg.norm(system @ assign - target)**2
        calibrated_error += np.linalg.norm(system @ pump - target)**2
        drift_error += np.linalg.norm(changed[-1] @ pump - target)**2
        power += np.linalg.norm(pump)**2
    energy = np.linalg.norm(w)**2
    return dict(block=block, input_per_aggressor_xt_db=in_db, output_per_aggressor_xt_db=out_db,
                ideal_lane_projection=perfect_projection, phase_drift_rad=phase_drift,
                relative_amplitude_drift=gain_jitter, seed=seed,
                max_block_condition=max_condition, minimum_singular_value=min_sv,
                fixed_uncalibrated_matrix_rms=np.sqrt(uncalibrated_error/energy),
                calibrated_matrix_rms=np.sqrt(calibrated_error/energy),
                drift_after_calibration_rms=np.sqrt(drift_error/energy),
                calibrated_pump_power_ratio=power/energy)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', type=int, default=8)
    args = ap.parse_args()
    address = [verify_addresses(b) for b in (2, 4, 8, 12, 16)]
    (HERE/'frequency-map.json').write_text(json.dumps(address, indent=2, default=int)+'\n')
    write_csv(HERE/'finite-packet.csv', [finite_burst(8, m) for m in (1, 2, 3, 4, 8, 16, 32, 64)])
    rows = []
    for incoming, outgoing in ((13, 24), (20, 24), (25, 30), (30, 35), (40, 40)):
        for ideal in (False, True):
            for seed in range(args.seeds):
                rows.append(calibration_trial(8, incoming, outgoing, seed, .02, .01, ideal))
    write_csv(HERE/'center-calibration.csv', rows)


if __name__ == '__main__':
    main()
