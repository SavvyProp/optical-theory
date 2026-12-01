"""Compare resident pump returns in the native width-64 model at matched loss."""

import argparse
import json
from pathlib import Path

from tapped_readout import DirectRefillReadoutStage, TappedReadoutMixin
from tapped_weight_bank import TappedWeightStage, case


class BothTapped(TappedReadoutMixin, TappedWeightStage):
    """Use the bypass on each resident SFG mask and on the fixed DFG tone."""


def compare(topology, loss_db, seed, calls, coupler, margin_db, visits, target, readout_loss_db,
            stage_margins, weight_tap, weight_reseed, dfg_pump_histories=1, gain_db=28.):
    stages = []
    if readout_loss_db is None:
        readout_loss_db = loss_db

    def build(*args, **kwargs):
        kwargs['dfg_pump_histories'] = dfg_pump_histories
        if topology == 'tapped':
            stage = BothTapped(*args, **kwargs, weight_storage_db=loss_db,
                               weight_tap=weight_tap, weight_reseed=weight_reseed,
                               readout_options={'common_loss_db': readout_loss_db})
        elif topology == 'weights':
            stage = TappedWeightStage(*args, **kwargs, weight_storage_db=loss_db,
                                      weight_tap=weight_tap, weight_reseed=weight_reseed,
                                      pump_return_loss_db=readout_loss_db)
        else:
            stage = DirectRefillReadoutStage(*args, **kwargs, pump_return_loss_db=loss_db,
                                            readout_loss_db=readout_loss_db)
        stages.append(stage)
        return stage

    result = case(64, 8, 1, visits, gain_db, 200000., 4., target, .03, 40., .03, seed,
                  'dense', 30., 30., 3.01, True, calls=calls, streams=3,
                  gain_margin_db=stage_margins if stage_margins is not None else margin_db,
                  feedback_coupler=coupler, stage_factory=build)
    result.update(topology=topology, shared_path_loss_db=loss_db, dfg_pump_histories=dfg_pump_histories,
                  readout_return_loss_db=readout_loss_db)
    if topology in ('weights', 'tapped'):
        result.update(weight_tap=weight_tap, weight_reseed=weight_reseed)
        result['weight_loops'] = [s.current.summary(64, calls) for s in stages]
    if topology == 'tapped':
        result['readout_ledgers'] = [s.term.ledger() for s in stages]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('topology', choices=['weights', 'tapped', 'coherent'])
    parser.add_argument('loss_db', type=float)
    parser.add_argument('seed', type=int)
    parser.add_argument('calls', type=int)
    parser.add_argument('--coupler', type=float, default=.78)
    parser.add_argument('--margin-db', type=float, default=.10)
    parser.add_argument('--stage-margins', type=float, nargs=2, metavar=('STAGE1', 'STAGE2'),
                        help='Individual output-amplifier margins in dB, overriding --margin-db')
    parser.add_argument('--readout-loss-db', type=float)
    parser.add_argument('--visits', type=int, default=1)
    parser.add_argument('--target', type=float, default=.65)
    parser.add_argument('--weight-tap', type=float, default=.25)
    parser.add_argument('--weight-reseed', type=int, default=0)
    parser.add_argument('--dfg-pump-histories', type=int, default=1,
                        help='Interleaved DFG pump packets. Use 2 for the five-visit, 1 GHz layout; '
                             'the historical model used 1.')
    parser.add_argument('--gain-db', type=float, default=28.,
                        help='Nominal gain used by the matrix compiler and calibrated output amplifier')
    a = parser.parse_args()
    if not 0 < a.weight_tap <= 1 or a.weight_reseed < 0:
        parser.error('Weight tap must be in (0, 1] and reseed period must be nonnegative.')
    if a.topology == 'coherent' and (a.weight_tap, a.weight_reseed) != (.25, 0):
        parser.error('Weight tap and reseed controls require an actively recirculated bank.')
    if a.topology == 'tapped' and a.visits != 1:
        parser.error('The tapped readout accepts one new vector per encounter.')
    if a.dfg_pump_histories < 1 or (a.topology == 'tapped' and a.dfg_pump_histories != 1):
        parser.error('Multiple pump histories require the coherent-refill DFG readout.')
    r = compare(**vars(a))
    variant = (f'-dfg{a.visits}-eta{a.target:g}' if (a.visits, a.target) != (1, .65) else '')
    if a.readout_loss_db is not None:
        variant += f'-readoutloss{a.readout_loss_db:g}'
    if (a.weight_tap, a.weight_reseed) != (.25, 0):
        variant += f'-wt{a.weight_tap:g}-reset{a.weight_reseed}'
    if a.dfg_pump_histories != 1:
        variant += f'-dfgpumps{a.dfg_pump_histories}'
    if a.gain_db != 28.:
        variant += f'-gain{a.gain_db:g}'
    margins = ('-'.join(f'{v:g}' for v in a.stage_margins) if a.stage_margins
               else f'{a.margin_db:g}')
    path = Path(__file__).with_name(
        f'tap-system-{a.topology}-loss{a.loss_db:g}-seed{a.seed}-n{a.calls}'
        f'-coupler{a.coupler:g}-margin{margins}{variant}.json')
    path.write_text(json.dumps(r, indent=2, allow_nan=False) + '\n')
