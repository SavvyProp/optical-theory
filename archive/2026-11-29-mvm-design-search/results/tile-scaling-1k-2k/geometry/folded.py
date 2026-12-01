"""Size a time-folded dense block product with coherent input and partial-sum storage."""

import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / 'spatial-awgr-4h' / 'comparison.json'
CELLS = ('Coded stationary 128, matched TE0/TE1', 'Alternate coded stationary 128',
         'Refined three-rail 288')


def calendar(q):
    frame = [(slot % (q + 1), slot % q) for slot in range(q * (q + 1))]
    productive = [(row, col) for row, col in frame if row < q]
    assert len(productive) == len(set(productive)) == q * q
    assert [col for row, col in frame[:q]] == list(range(q))
    assert [row for row, col in frame[-(q + 1):-1]] == list(range(q))
    return frame


def passive(q, lap_loss_db):
    ell = 10 ** (-lap_loss_db / 10)
    # Every output row receives q successive partials, separated by q+1 slots.
    output_norm = sum(ell ** -m for m in range(q))
    # Column j's dummy tap is its (j+1)th return. Its other q taps are productive.
    column_norms = [sum(ell ** -m for m in range(q + 1) if m != j + 1) for j in range(q)]
    restoration = output_norm * max(column_norms)
    return dict(lap_loss_db=lap_loss_db, equalized_input_field=1 / math.sqrt(max(column_norms)),
                coherent_sum_field=1 / math.sqrt(output_norm),
                ideal_required_compensation_power_db=10 * math.log10(restoration))


def layer(w, x, b, pc):
    """Use real, unitary variable taps, including dummy returns, on the native time frame."""
    n, q = len(x), math.ceil(len(x) / b)
    inputs = [x[start:start + b].copy() for start in range(0, n, b)]
    rows = [slice(start, min(start + b, n)) for start in range(0, n, b)]
    stored = [np.zeros_like(chunk) for chunk in inputs]
    output_scale = np.zeros(q)
    input_scale = np.ones(q)
    a = pc['equalized_input_field']
    transmission = 10 ** (-pc['lap_loss_db'] / 20)
    for i, j in calendar(q):
        if i < q:
            port = a / input_scale[j]
            assert port <= 1 + 1e-8
            new = w[rows[i], rows[j]] @ (port * inputs[j])
            residual = math.sqrt(max(0.0, 1 - port ** 2))
            inputs[j] *= residual
            input_scale[j] *= residual
            if output_scale[i] == 0:
                stored[i] = new
                output_scale[i] = 1
            else:
                old_scale = transmission * output_scale[i]
                beta = 1 / math.sqrt(1 + old_scale ** -2)
                r, t = beta, beta / old_scale
                assert abs(r ** 2 + t ** 2 - 1) < 1e-12
                stored[i] = r * new + t * (transmission * stored[i])
                output_scale[i] = beta
        inputs[j] *= transmission
        input_scale[j] *= transmission
    assert np.max(np.abs(output_scale - pc['coherent_sum_field'])) < 1e-12
    return np.concatenate(stored) / (a * pc['coherent_sum_field'])


def ideal_witness(n, b):
    seeded = np.random.default_rng(33481 + n + b)
    w1, w2 = [seeded.normal(size=(n, n)) / math.sqrt(n) for _ in range(2)]
    x = seeded.normal(size=n)
    pc = passive(math.ceil(n / b), 1.08)
    y = layer(w1, x, b, pc)
    z = layer(w2, y, b, pc)
    ref = w1 @ x
    out = w2 @ ref
    return dict(native_block_dim=b, global_dim=n, data_roundtrip_db=1.08,
                first_relative_l2=float(np.linalg.norm(y - ref) / np.linalg.norm(ref)),
                cascaded_relative_l2=float(np.linalg.norm(z - out) / np.linalg.norm(out)))


def main():
    entries = json.loads(SOURCE.read_text())['entries']
    result = dict(boundary='Unqualified packed optical site and timing estimates. No folded energy or precision claim.',
                  input_output='q consecutive native-comb time slots per vector in row/column order',
                  optimistic_gate_site_mm2=1.9 * .25, individual_fiber_landing_mm2=.0381,
                  external_group_velocity_m_per_ns=.2, cases=[], ideal_cascade=[])
    for name in CELLS:
        chosen = {r['workload']: r for r in entries if r['architecture'] == name}
        cell = chosen['resident96']
        b, rails = cell['n'], cell['native_spatial_rails']
        tau = 1 / cell['rate_gvec_s']
        for n in (1024, 2048):
            q = math.ceil(n / b)
            frame = calendar(q)
            area = cell['occupied_optical_mm2'] + rails * (3 * 1.9 * .25 + 4 * .0381)
            period = tau * len(frame)
            tops = 2 * n ** 2 / (1000 * period)
            result['cases'].append(dict(base=name, global_dim=n, tile_dim=b, blocks_per_axis=q,
                rails=rails, matrix_guides=cell['matrix_nonlinear_guides'],
                tile_gain_guides=cell['additional_nonlinear_guides'], added_variable_couplers_and_gates=3 * rails,
                added_data_fiber_landings=4 * rails, optical_fifo_rings=2 * rails,
                tile_area_mm2=cell['occupied_optical_mm2'], packed_projection_mm2=area,
                tile_issue_ns=tau, productive_tile_evals=q**2, dummy_tile_intervals=q,
                useful_fraction_of_evaluated_tile_MACs=(n / (q * b)) ** 2,
                input_stored_time_addresses_per_rail=q, output_stored_time_addresses_per_rail=q + 1,
                fiber_m_per_input_and_output_ring=[.2 * q * tau, .2 * (q + 1) * tau],
                full_vector_period_ns=period, full_vector_Mvec_s=1000 / period,
                useful_timing_TOPS=tops, useful_timing_TOPS_per_mm2=tops / area,
                one_internal_stream_timing_TOPS=tops / 2,
                required_gain_sensitivity=[passive(q, db) for db in (0., .25, 1.08, 3.)],
                archived_standalone_tile_energy_fj_mac={k: v['energy_fj_mac_range'] for k, v in chosen.items()}))
    for n in (1024, 2048):
        for b in (128, 288):
            result['ideal_cascade'].append(ideal_witness(n, b))
    (HERE / 'folded.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
