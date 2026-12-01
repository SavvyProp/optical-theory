"""Test tapped, actively recirculated complex SFG weight masks on fresh native inputs."""
import argparse
import json
from math import sqrt
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "semantic" / "sfg"))
from integrated_native import Stage, case
from calibrated_return import ControlledBank
from grouped_circular_stress import depleted
from inverse_program import PUMP_PHOTON_FJ
from packed_reservoir import Bank


class TappedWeights(Bank):
    """Store the working-arm-normalized reservoir field and its actual residual."""

    def __init__(self, stage, learn):
        super().__init__(stage.n, stage.l, stage.up, stage.weight_storage_db, 0.,
                         stage.weight_skew_ps, 0., 0., np.random.default_rng(stage.seed + 62011))
        self.indices = stage.indices
        self.tap = stage.weight_tap
        self.arm_transfer = sqrt(stage.weight_work_transmission)
        self.efficiency = stage.weight_efficiency
        self.ase = stage.weight_ase
        self.period = stage.weight_reseed
        self.learn = learn
        self.mean = {}
        self.count = 0
        self.power_gains = {}
        self.calls = []
        self.wall_seed_pj = 0.
        self.wall_gain_pj = 0.

    def reset(self):
        super().reset()
        if self.period and self.count % self.period == 0:
            self.store.clear()
        self.count += 1
        self.calls.append(dict(seed_wall_pj=0., amplifier_wall_pj=0., mask_error=0.,
                               mask_norm=0., signal_disturbance=0.))

    def __call__(self, data, target, idler, slope, mode):
        slot = self.slot
        self.slot += 1
        qnorm = float(np.vdot(target, target).real)
        unit = PUMP_PHOTON_FJ / (1000 * self.ns)
        row = self.calls[-1]
        t = self.tap
        cold_wall = qnorm * unit / (t * .25)
        seed_wall = gain_wall = 0.
        if slot not in self.store or self.learn:
            working = np.broadcast_to(target, data.shape)
            seed_wall = cold_wall
        else:
            previous, returned = self.store[slot]
            if slot not in self.power_gains:
                # Set one complex bypass coefficient per mask from independent
                # calibration packets. No new full mask enters on later reads.
                template = self.mean[slot][None, :]
                if self.tau:
                    template = self.phase_path(template)
                h = np.vdot(target, template[0]) / qnorm
                if t == 1:
                    self.power_gains[slot] = 1 / (self.r * h)
                else:
                    self.power_gains[slot] = (1 / self.r - t * h) / (1 - t)
            b = self.power_gains[slot]
            if self.tau:
                returned = self.phase_path(returned)
            if t == 1:
                working = self.r * b * returned
                amp_input = returned
                input_weight = 1.
                noise_to_work = self.r
            else:
                working = self.r * ((1 - t) * b * previous + t * returned)
                amp_input = previous
                input_weight = (1 - t) / t
                noise_to_work = self.r * sqrt(t * (1 - t))
            gain = abs(b) ** 2
            extra = max(gain - 1, 0.)
            prior_energy = np.mean(np.sum(abs(amp_input)**2, axis=-1)) * unit
            added = extra * input_weight * prior_energy
            if self.ase and extra:
                # Quantum-limited phase-insensitive gain, one complex ASE
                # sample per orthogonal mode. project() implements the physical
                # stored pump-mode filter even over the finite guard interval.
                noise = (self.rng.standard_normal(data.shape)
                         + 1j * self.rng.standard_normal(data.shape)) * sqrt(self.ns*extra/2)
                passed = self.project(noise)
                working += noise_to_work * passed
                added += len(self.indices) * extra * PUMP_PHOTON_FJ / 1000
            gain_wall = added / self.efficiency
        data_out, generated = depleted(data, working, idler, slope, 12)
        pump_out, _ = depleted(working, data, idler, slope, 12)
        recovered = self.project(pump_out)
        if self.arm_transfer != 1.:
            recovered *= self.arm_transfer
        if self.learn:
            self.mean[slot] = recovered.mean(axis=0)
        self.store[slot] = working, recovered
        row['mask_norm'] += qnorm
        row['mask_error'] += np.mean(np.sum(abs(working - target)**2, axis=-1))
        row['signal_disturbance'] += np.mean(np.sum(abs(recovered - working)**2, axis=-1))
        self.wall_seed_pj += seed_wall
        self.wall_gain_pj += gain_wall
        row['seed_wall_pj'] += seed_wall
        row['amplifier_wall_pj'] += gain_wall
        # Stage's common ledger expects optical-equivalent pump pJ at 25%.
        self.total[0] += .25 * cold_wall
        self.total[1] += .25 * (seed_wall + gain_wall)
        return data_out, generated

    def summary(self, width, calls):
        rows = self.calls[-calls:]
        scale = 1000 / width**2
        return {
            'seed_wall_fj_mac': sum(v['seed_wall_pj'] for v in rows) * scale / calls,
            'gain_wall_fj_mac': sum(v['amplifier_wall_pj'] for v in rows) * scale / calls,
            'working_mask_relative_rms_per_vector': [
                sqrt(v['mask_error'] / v['mask_norm']) for v in rows],
            'recovered_minus_working_relative_rms_per_vector': [
                sqrt(v['signal_disturbance'] / v['mask_norm']) for v in rows],
            'amp_power_gain_db_range': [
                float(np.min(20*np.log10(np.abs(list(self.power_gains.values()))))),
                float(np.max(20*np.log10(np.abs(list(self.power_gains.values())))))
            ] if self.power_gains else [],
        }


class TappedWeightStage(Stage):
    def __init__(self, *args, weight_tap=.25, weight_storage_db=.8,
                 weight_efficiency=.20, weight_ase=True, weight_reseed=0,
                 weight_skew_ps=0., weight_work_transmission=1., **kwargs):
        self.weight_tap = weight_tap
        self.weight_work_transmission = weight_work_transmission
        self.weight_storage_db = weight_storage_db
        self.weight_efficiency = weight_efficiency
        self.weight_ase = weight_ase
        self.weight_reseed = weight_reseed
        self.weight_skew_ps = weight_skew_ps
        super().__init__(*args, **kwargs)

    def bank(self, learn=False):
        return TappedWeights(self, learn)


class MatchedCoherentWeightStage(Stage):
    """Use the same weight-return loss independently of the DFG return loop."""
    def __init__(self, *args, weight_storage_db, weight_skew_ps, **kwargs):
        self.weight_storage_db = weight_storage_db
        self.weight_skew_ps = weight_skew_ps
        super().__init__(*args, **kwargs)

    def bank(self, learn=False):
        bank = ControlledBank(self.n, self.l, self.up, self.weight_storage_db, '-0.5',
                              self.weight_skew_ps, 0., 0., np.random.default_rng(self.seed),
                              controller='mean', learn=learn, known_delay=True)
        bank.indices = self.indices
        return bank


def run(args):
    stages = []
    def factory(*stage_args, **kwargs):
        if args.coherent:
            stage = MatchedCoherentWeightStage(*stage_args, weight_storage_db=args.loss_db,
                                               weight_skew_ps=args.skew_ps, **kwargs)
        else:
            stage = TappedWeightStage(*stage_args, weight_tap=args.tap,
                                      weight_storage_db=args.loss_db,
                                      weight_efficiency=args.amp_eff,
                                      weight_ase=not args.no_ase, weight_reseed=args.reseed,
                                      weight_work_transmission=args.work_transmission,
                                      weight_skew_ps=args.skew_ps, **kwargs)
        stages.append(stage)
        return stage

    out = case(64, 8, 1, args.visits, 28., 200000., 4., args.target, .03, 40., .03,
               args.seed, 'dense', 30., 30., 3.01, True, calls=args.calls, streams=3,
               gain_margin_db=args.margin_db, feedback_coupler=.78, stage_factory=factory)
    if not args.coherent:
        out['weight_loops'] = [s.current.summary(64, args.calls) for s in stages]
    out['weight_tap_settings'] = vars(args)
    out['scope'] = ('Eight SFG guides, eight masked returns per guide. Fixed target masks on each '
                    'of 64 chronological pump slots; each next read serves an independent input. '
                    'DFG and output amplifier unchanged. Coherent bypass gain/phase set once from '
                    '24 independent calibration vectors. 25% electricity-to-seeded-pump, specified '
                    'incremental amplifier efficiency, unsaturated flat gain over the finite pulses, '
                    'permitted common pumped-band gain; excludes standby, controls, calibration, '
                    'excess out-of-band ASE, and recovery/saturation of the pump amplifier.')
    if args.coherent:
        out['scope'] = ('Temperature- and phase-stable matched coherent-refill comparator on the '
                        'specified weight return, with its scalar coupler optimized for each mask '
                        'from the 24 training vectors. DFG remains on its original 0.8 dB return.')
    pair = np.asarray(out['per_column_group_error'])
    out['last_quarter_group_rms'] = float(np.sqrt(np.mean(pair[-max(1, len(pair)//4):]**2)))
    return out


def summarize_one_pass():
    rows = []
    for path in sorted(HERE.glob('tapped-weight-*-dfg1-*.json')):
        run_data = json.loads(path.read_text())
        errors = np.asarray(run_data['per_column_group_error'])
        tail = max(1, len(errors) // 4)
        masks = []
        for bank in run_data.get('weight_loops', []):
            readings = np.asarray(bank['working_mask_relative_rms_per_vector'])
            above = np.flatnonzero(readings > .05)
            masks.append(dict(
                first_above_5pct=int(above[0] + 1) if len(above) else None,
                final_relative=float(readings[-1]),
                final_quarter_rms=float(np.sqrt(np.mean(readings[-tail:]**2))),
                peak=float(np.max(readings)), gain_wall_fj_mac=bank['gain_wall_fj_mac'],
                seed_wall_fj_mac=bank['seed_wall_fj_mac']))
        rows.append(dict(
            file=path.name, masks=masks,
            weight_fj_mac=[s['weight'] for s in run_data['actual_stage_rails_fj']],
            total_fj_mac=run_data['actual_each_stage_fj'],
            two_stage_field_error=run_data['native_two_stage_weighted_rms'],
            worst_gain_db=min(x[0] for x in run_data['each_stage_heldout_gain_db_quantiles']),
            last_quarter_group_rms=float(np.sqrt(np.mean(errors[-tail:]**2))),
            final_group_error=float(errors[-1])))
    return dict(
        scope='64 x 64 dense real weights, three independent vector streams, one DFG visit.',
        mask_measure=('Field deviation from each slot target, pooled in squared norm across '
                      'the 64 masks and three independent streams. A 5% illustrative '
                      'threshold flags the first crossing. A null value means the run ended '
                      'before crossing.'),
        last_quarter='RMS of the last floor(N/4) per-vector-group two-stage field errors.',
        rows=rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--summarize', action='store_true',
                    help='Summarize the existing one-pass DFG weight-bank trials')
    ap.add_argument('--calls', type=int, default=17)
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--tap', type=float, default=.25)
    ap.add_argument('--loss-db', type=float, default=.8)
    ap.add_argument('--amp-eff', type=float, default=.20)
    ap.add_argument('--margin-db', type=float, default=.10)
    ap.add_argument('--skew-ps', type=float, default=0.)
    ap.add_argument('--work-transmission', type=float, default=1.,
                    help='Post-guide work-arm power transmission before recombination')
    ap.add_argument('--reseed', type=int, default=0)
    ap.add_argument('--no-ase', action='store_true')
    ap.add_argument('--coherent', action='store_true', help='Control with coherent per-mask refill')
    ap.add_argument('--visits', type=int, default=1)
    ap.add_argument('--target', type=float, default=.65)
    args = ap.parse_args()
    if args.summarize:
        (HERE / 'tapped-weight-comparison.json').write_text(
            json.dumps(summarize_one_pass(), indent=2, allow_nan=False) + '\n')
        sys.exit(0)
    if not 0 < args.tap <= 1 or not 0 < args.amp_eff <= 1 or args.loss_db < 0:
        ap.error('Require a tap between zero and one, positive efficiency, and nonnegative loss')
    if not 0 < args.work_transmission <= 1 or (args.coherent and args.work_transmission != 1):
        ap.error('Variable work-arm transmission applies to active loops and must be in (0,1]')
    result = run(args)
    name = (f'tapped-weight-seed{args.seed}-n{args.calls}-t{args.tap:g}-loss{args.loss_db:g}'
            f'-eff{args.amp_eff:g}-reset{args.reseed}-skew{args.skew_ps:g}'
            f'-ase{int(not args.no_ase)}-dfg{args.visits}-eta{args.target:g}.json')
    if args.coherent:
        name = f'tapped-weight-coherent-seed{args.seed}-n{args.calls}-loss{args.loss_db:g}-skew{args.skew_ps:g}-dfg{args.visits}-eta{args.target:g}.json'
    elif args.work_transmission != 1.:
        name = name.replace('.json', f'-work{args.work_transmission:g}.json')
    if args.margin_db != .10:
        name = name.replace('.json', f'-margin{args.margin_db:g}.json')
    (HERE / name).write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
