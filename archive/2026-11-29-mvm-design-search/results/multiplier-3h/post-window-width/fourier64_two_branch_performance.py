"""Check basis transfer and loaded two-stage performance of the 400 Mvector/s layout."""

import argparse
import json
from pathlib import Path

import numpy as np

from fourier128_basis import check_matrix
from fourier64_register import field_windows
from tapped_weight_bank import TappedWeightStage, case


def loaded(args):
    # The existing register calculator evaluates ends 7, 15, ..., 63.
    # Here the first and second endpoints are Fourier indices 31 and 63.
    ends = np.arange(7, 64, 8)
    windows = field_windows(1.5, .03, 40.)[np.isin(ends, [31, 63])]
    stages = []
    tap = 1. if args.direct_masks else .25
    refresh = 1 if args.direct_masks else 64

    def build(*params, **kwargs):
        stage = TappedWeightStage(
            *params, **kwargs, vector_period_ps=2500., dfg_pump_histories=1,
            weight_tap=tap, weight_reseed=refresh, weight_storage_db=args.return_loss_db,
            pump_return_loss_db=.8, branch_window_transmission=windows,
        )
        stages.append(stage)
        return stage

    result = case(64, 2, 1, 5, args.gain_db, args.brightness, 4., .756, .03, 40., .03,
                  args.seed, 'dense', 30., 30., 3.01, True, calls=args.calls, streams=3,
                  gain_margin_db=args.margins, feedback_coupler=.78, stage_factory=build)
    result['register_ends'] = [31, 63]
    result['weight_power_tap'] = tap
    result['weight_refresh_interval_vectors'] = refresh
    result['weight_common_return_db'] = None if args.direct_masks else args.return_loss_db
    result['mask_delivery'] = ('Directly supplied once per SFG visit, every vector; no weight return.'
                               if args.direct_masks else 'Resident tapped weight loop with periodic refill.')
    result['one_DFG_residual_path_db'] = .8
    result['dfg_pump_histories'] = 1
    result['weight_loops'] = [s.current.summary(64, args.calls) for s in stages]
    result['amplifier_recovery_persistence_per_vector'] = .35
    result['scope'] = ('Conditional on the specified whole-loop losses, 4x archive conversion slope, '
                       '1.5 ps matched register edges, flat and calibrated gain/phase, and isolated '
                       'accepted windows. Sampled signed-real independent inputs on one pair of '
                       'row-normalized matrices, with both optical quadratures propagated. Electrical '
                       'controls, static bias, source hardware, and calibration costs excluded.')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basis', action='store_true')
    parser.add_argument('--direct-masks', action='store_true',
                        help='Supply each SFG work pulse optically at every visit with no storage or tap.')
    parser.add_argument('--calls', type=int, default=64)
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--margins', nargs=2, type=float, default=[.1, .16])
    parser.add_argument('--gain-db', type=float, default=28.)
    parser.add_argument('--brightness', type=float, default=200000.)
    parser.add_argument('--return-loss-db', type=float, default=.1)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.basis:
        rng = np.random.default_rng(4191)
        record = dict(seed=4191, width=64, branches=2, visits_per_SFG_guide=32, DFG_visits=5,
                      basis_inputs_per_matrix=64, complex_probes_per_matrix=4,
                      scope='Linear periodic weak SFG, undepleted DFG; no energy claim.',
                      results=[check_matrix(rng, complex_w, 2, 64, 5) for complex_w in (False, True)])
    else:
        record = loaded(args)
    args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
