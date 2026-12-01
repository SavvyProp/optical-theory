"""Calibrate and run the 64 × 64 Fourier MVM with switched circular time registers."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from tapped_readout import DirectRefillReadoutStage
from tapped_weight_bank import TappedWeightStage, case


def field_windows(edge_ps, loss_db, extinction_db, samples=1280, *, width=64, ends=None):
    """Input-time transmission through the correct arm in the accepted 40 ps slot.

    The first MZI changes long to short at T-s. The second changes short to
    long at output phase s. A source sample has exactly one causal path into
    this window. Wrong-arm samples fall into adjacent 40 ps windows.
    """
    t = (np.arange(samples) + .5) * 40. / samples
    def step(delta):
        return (delta >= 0).astype(float) if edge_ps == 0 else ndtr(delta * 2.563103 / edge_ps)

    leakage_angle = np.arctan(10. ** (-extinction_db / 20.))
    swing = np.pi / 2. - 2. * leakage_angle
    windows = []
    for end in range(7, 64, 8) if ends is None else ends:
        shift = end * 40. / width
        head = t < 40. - shift
        out_phase = (t + shift) % 40.
        a_in = leakage_angle + swing * step(t - (40. - shift))
        a_out = leakage_angle + swing * step(out_phase - shift)
        transmit = np.where(head, np.cos(a_in) * np.sin(a_out),
                            np.sin(a_in) * np.cos(a_out))
        windows.append(transmit * 10. ** (-2. * loss_db / 20.))
    return np.array(windows)


def run(args):
    windows = field_windows(args.edge_ps, args.gate_loss_db, args.extinction_db)
    stages = []
    def build(*stage_args, **kwargs):
        kwargs.update(dfg_pump_histories=2, branch_window_transmission=windows)
        if args.coherent:
            stage = DirectRefillReadoutStage(*stage_args, **kwargs,
                                            pump_return_loss_db=args.loss_db, readout_loss_db=.8)
        else:
            stage = TappedWeightStage(*stage_args, **kwargs, weight_tap=args.tap,
                                      weight_reseed=args.reseed, weight_storage_db=args.loss_db,
                                      pump_return_loss_db=.8)
        stages.append(stage)
        return stage

    r = case(64, 8, 1, 5, args.gain_db, 200000., 4., .756, .03, 40., .03,
             args.seed, 'dense', 30., 30., 3.01, True, calls=args.calls, streams=3,
             gain_margin_db=args.margins, feedback_coupler=args.coupler, stage_factory=build)
    r.update(topology='coherent' if args.coherent else 'weights',
             dfg_pump_histories=2, shared_path_loss_db=args.loss_db, readout_return_loss_db=.8,
             register=dict(edge_ps=args.edge_ps, gate_loss_db=args.gate_loss_db,
                           extinction_db=args.extinction_db, per_branch_mean_power_transmission=
                           np.mean(windows**2, axis=1).tolist(),
                           assumption='Finite 10–90% RF control edges through matched MZIs, '
                           'calibrated carrier phases, 40 ps input and accepted output windows. '
                           'DFG sees only this window; filter impulse responses and out-of-window '
                           'leakage into another active DFG slot require separate characterization.'))
    if not args.coherent:
        r.update(weight_tap=args.tap, weight_reseed=args.reseed,
                 weight_loops=[s.current.summary(64, args.calls) for s in stages])
    return r


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calls', type=int, default=256)
    p.add_argument('--tap', type=float, default=.25)
    p.add_argument('--reseed', type=int, default=64)
    p.add_argument('--loss-db', type=float, default=.1)
    p.add_argument('--gain-db', type=float, default=27.)
    p.add_argument('--margins', nargs=2, type=float, default=[.16, .21])
    p.add_argument('--seed', type=int, default=101)
    p.add_argument('--edge-ps', type=float, default=1.5)
    p.add_argument('--gate-loss-db', type=float, default=.03)
    p.add_argument('--extinction-db', type=float, default=40.)
    p.add_argument('--coherent', action='store_true', help='Use the externally replenished weight bank.')
    p.add_argument('--coupler', type=float, default=.78, help='Field return coefficient for coherent control.')
    a = p.parse_args()
    if min(a.edge_ps, a.gate_loss_db, a.loss_db, a.reseed) < 0 or a.calls < 1:
        p.error('Invalid negative loss, time or refresh interval, or empty workload.')
    record = run(a)
    bank = f'coherent{a.coupler:g}' if a.coherent else f'tap{a.tap:g}-reseed{a.reseed}'
    name = (f'fourier64-reg-edge{a.edge_ps:g}-loss{a.gate_loss_db:g}-er{a.extinction_db:g}'
            f'-seed{a.seed}-n{a.calls}-wloss{a.loss_db:g}-{bank}'
            f'-gain{a.gain_db:g}-trim{a.margins[0]:g}-{a.margins[1]:g}.json')
    Path(__file__).with_name(name).write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
