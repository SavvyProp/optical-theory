"""Single-encounter DFG with a split, amplified bypass, and coherent pump return."""
import argparse
import json
from math import sqrt
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "models"))
sys.path.insert(0, str(HERE.parent / "semantic" / "sfg"))
from integrated_native import Stage, case
from grouped_circular_stress import depleted, to_time
from inverse_program import COUPLING, PUMP_PHOTON_FJ
from serial_terminal import design

PUMP_PHOTON_PJ = PUMP_PHOTON_FJ / 1000
SOURCE_EFFICIENCY = 0.25


class TappedReadout:
    def __init__(self, stage, tap=.25, amp_efficiency=.20, work_return=1.,
                 common_loss_db=None, ase=True, refresh=0):
        if stage.tm != 1 or stage.l != 1:
            raise ValueError("This pump circuit requires one DFG encounter in one band.")
        if not 0 < tap < 1 or not 0 < amp_efficiency <= 1 or not 0 <= work_return <= 1:
            raise ValueError("Invalid tap, amplifier efficiency, or work-arm return.")
        self.stage = stage
        self.tap = tap
        self.amp_efficiency = amp_efficiency
        self.work_transmission = sqrt(work_return)
        common_loss_db = stage.pump_return_loss_db if common_loss_db is None else common_loss_db
        if common_loss_db < 0 or refresh < 0:
            raise ValueError("A passive path has nonnegative loss and refresh period.")
        self.common_transmission = 10 ** (-common_loss_db / 20)
        self.tone = -stage.u[0] / (COUPLING * sqrt(stage.sl))
        self.target = self.tone / sqrt(tap)
        self.ase = ase
        self.refresh = refresh
        self.rng = np.random.default_rng(stage.seed + 70213)
        self.state = None
        self.returned_work = None
        self.time = 0
        self.native_mem = {}
        self.charge = 0.
        self.cold_wall = 0.
        self.amp_wall = 0.
        self.work_growth = 0.
        self.return_sidebands = 0.
        self.pump_mse = 0.
        self.max_pump_error = 0.
        self.starts = 0
        self.amp_gain_min = np.inf
        self.amp_gain_max = 0.

    def _next_reservoir(self, streams):
        if self.state is None or self.refresh and self.time % self.refresh == 0:
            self.starts += 1
            self.cold_wall += self.target ** 2 * PUMP_PHOTON_PJ / SOURCE_EFFICIENCY
            return np.full((streams, 1), self.target, dtype=complex)

        # Scalar amplitude feedback uses the previous circulating power and the
        # calibrated passive working-arm transmission. Actual returned fields
        # contain the preceding vector's coherent pump gain and phase.
        t = self.tap
        b = (abs(self.target) / (self.common_transmission * abs(self.state))
             - t * self.work_transmission) / (1 - t)
        b = np.maximum(b, 0.)
        excess_power_gain = np.maximum(b*b - 1, 0)
        self.amp_gain_min = min(self.amp_gain_min, float(np.min(b*b)))
        self.amp_gain_max = max(self.amp_gain_max, float(np.max(b*b)))
        amplified = sqrt(1-t) * b * self.state
        if self.ase:
            # One filtered pump tone, one phase-insensitive amplifier at the
            # quantum limit. Its other optical modes and their electrical cost
            # are omitted. The loop restores amplitude only, never phase.
            dz = (self.rng.normal(size=self.state.shape)
                  + 1j*self.rng.normal(size=self.state.shape)) / sqrt(2)
            amplified += np.sqrt(excess_power_gain) * dz
        stimulated = np.mean((1-t) * abs(self.state)**2 * excess_power_gain)
        spontaneous = np.mean(excess_power_gain) if self.ase else 0.
        self.amp_wall += (stimulated + spontaneous) * PUMP_PHOTON_PJ / self.amp_efficiency
        return self.common_transmission * (
            sqrt(1-t)*amplified + sqrt(t)*self.work_transmission*self.returned_work)

    def apply(self, raw):
        s = self.stage
        self.state = self._next_reservoir(len(raw))
        p = np.broadcast_to(sqrt(self.tap)*self.state, (len(raw), s.ns))
        e = abs(p[:,0]/self.tone - 1)
        self.pump_mse += float(np.mean(e**2))
        self.max_pump_error = max(self.max_pump_error, float(np.max(e)))
        ring = self.time % s.ct['pipeline_periods']
        acc = np.zeros_like(p)
        if ring in self.native_mem:
            acc += s.leak*self.native_mem[ring]
        cur = to_time(raw[:,0], s.ns)*s.th
        new, _ = depleted(acc, p, cur, s.sl, 12)
        pp, _ = depleted(p, acc, cur, s.sl, 12)
        added_pump = np.mean(abs(pp)**2 - abs(p)**2)
        added_native = np.mean(abs(new)**2 - abs(acc)**2)
        if abs(added_pump - added_native) > 2e-5*max(1.,np.mean(abs(cur)**2),np.mean(abs(new)**2)):
            raise ValueError("Single-encounter DFG photon balance failed.")
        self.returned_work = pp.mean(axis=-1, keepdims=True)
        self.work_growth += added_pump * PUMP_PHOTON_PJ
        self.return_sidebands += np.mean(abs(pp-self.returned_work)**2)*PUMP_PHOTON_PJ
        hops = s.ct['clearing_slots']+1
        self.native_mem[ring] = (new*s.leak**hops*s.th**s.ct['clearing_slots']
                                 * 10**(-(.25+s.dt)*hops/20))
        self.time += 1
        # integrated_native converts its optical-equivalent terminal charge
        # to wall energy using the source efficiency. Carry the correct wall
        # cost of both the source and the bypass amplifier through that API.
        self.charge = SOURCE_EFFICIENCY*(self.cold_wall+self.amp_wall)
        return np.fft.fft(s.th*new, axis=-1)[:,:s.n]/s.ns

    def ledger(self):
        scale = 1000/(self.time*self.stage.n**2)
        return dict(cold_starts=self.starts,
                    stored_optical_pj=self.target**2*PUMP_PHOTON_PJ,
                    target_guide_optical_pj=self.tone**2*PUMP_PHOTON_PJ,
                    cold_source_fj_mac=scale*self.cold_wall,
                    bypass_amplifier_fj_mac=scale*self.amp_wall,
                    matched_tone_rms_error=sqrt(self.pump_mse/self.time),
                    matched_tone_max_error=self.max_pump_error,
                    dfg_pump_growth_pj_per_vector=self.work_growth/self.time,
                    discarded_pump_sidebands_pj_per_vector=self.return_sidebands/self.time,
                    bypass_power_gain_range=([self.amp_gain_min,self.amp_gain_max]
                                              if np.isfinite(self.amp_gain_min) else None))


class TappedReadoutMixin:
    def __init__(self, *args, readout_options=None, **kwargs):
        self.readout_options = dict(readout_options or {})
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        self.term = TappedReadout(self, **self.readout_options)


class TappedReadoutStage(TappedReadoutMixin, Stage):
    pass


class DirectRefillReadoutStage(Stage):
    """The original returned tone plus external refill, at a chosen readout-only loss."""
    def __init__(self, *args, readout_loss_db, **kwargs):
        if readout_loss_db < 0:
            raise ValueError("Readout loss must be nonnegative.")
        self.readout_loss_db = readout_loss_db
        super().__init__(*args, **kwargs)

    def reset(self):
        super().reset()
        # The archived matched coupler evaluates 0/0 at exactly unit return.
        # Its lossless limit has zero refill and admits the full residual.
        self.term.ret = min(10**(-self.readout_loss_db/20), np.nextafter(1., 0.))


def write_projection_summary():
    """Extrapolate cold fills and observed in-window mean replenishment separately."""
    rows = []
    for path in sorted(HERE.glob('tap-readout-*n64-same*.json')):
        r = json.loads(path.read_text())
        opts = r['tapped_readout_options']
        h = r['calls']
        if opts['refresh'] or h < 2:
            continue
        tapped = 'readout_ledgers' in r
        angle, _ = design(1, r['eta'], 1, .25, .08, .25, .3, groups=1)
        photons = angle[0]**2 / (COUPLING**2 * r['slope'])
        cold_direct = photons * PUMP_PHOTON_FJ / (SOURCE_EFFICIENCY*r['n']**2)
        stages = []
        for i, rail in enumerate(r['actual_stage_rails_fj']):
            cold_dfg = (h*r['readout_ledgers'][i]['cold_source_fj_mac']
                        if tapped else cold_direct)
            cold_sfg = rail['cold_weight']
            steady_dfg = (h*rail['terminal'] - cold_dfg)/(h-1)
            steady_sfg = (h*rail['weight'] - cold_sfg)/(h-1)
            steady = steady_sfg + steady_dfg + rail['signal_amplifier']
            first = cold_sfg + cold_dfg + rail['signal_amplifier']
            stages.append(dict(simulated_fj_mac=r['actual_each_stage_fj'][i],
                               projected_at_1000=steady+(first-steady)/1000,
                               projected_long_train=steady,
                               recurring_dfg_fj_mac=steady_dfg))
        rows.append(dict(source=path.name, tapped=tapped, calls=h, seed=r['seed'],
                         loss_db=opts['common_loss_db'], work_return=opts['work_return'],
                         conversion=r['eta'], stages=stages,
                         two_stage_relative_rms=r['native_two_stage_weighted_rms'],
                         minimum_sampled_gain_db=min(v[0] for v in
                                                     r['each_stage_heldout_gain_db_quantiles'])))
    summary = dict(energy_unit='electrical fJ / useful 64x64 scalar MAC',
                   projection=('One cold DFG and one cold matrix for the first column. Subsequent '
                               'columns use the observed post-fill mean SFG and DFG costs. Signal '
                               'amplifier uses its observed overall mean. No periodic resets or '
                               'extrapolation of sampled gain, fidelity or pump lifetime.'), rows=rows)
    (HERE/'tap-readout-summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')


def run(seed, calls, opts, target=.65, fresh=False, direct_refill=False):
    stages = []
    def factory(*args, **kwargs):
        if direct_refill:
            stage = DirectRefillReadoutStage(*args, readout_loss_db=opts['common_loss_db'], **kwargs)
        else:
            stage = TappedReadoutStage(*args, readout_options=opts, **kwargs)
        stages.append(stage)
        return stage
    r = case(64, 8, 1, 1, 28., 200000., 4., target, .03, 40., .03, seed,
             'dense', 30., 30., 3.01, True, versions='fresh' if fresh else 'same',
             calls=calls, streams=3, gain_margin_db=.1, feedback_coupler=.78,
             stage_factory=factory)
    r['tapped_readout_options'] = opts
    if direct_refill:
        r['readout_circuit'] = 'one-encounter direct coherent refill; unchanged SFG bank'
        return r
    r['readout_circuit'] = 'one-encounter extra working tap with amplified bypass'
    r['readout_ledgers'] = [s.term.ledger() for s in stages[-2:]]
    r['assumptions'] = ('One new complete idler vector per cycle and one DFG encounter. Matched splitter/'
                        'combiner, ideal optical filtering; scalar amplitude feedback using previous pump '
                        'power, coherent return from the actual three-wave interaction; bypass pump '
                        'amplifier ASE only in the retained tone, no saturation cap or technical phase '
                        'drift. Incremental electrical extraction only; excludes standby, controller, '
                        'mask generation, and calibration. No refill is charged after the final read.')
    return r


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed',type=int,default=101)
    parser.add_argument('--calls',type=int,default=17)
    parser.add_argument('--tap',type=float,default=.25)
    parser.add_argument('--amp-efficiency',type=float,default=.20)
    parser.add_argument('--common-loss-db',type=float,default=.8)
    parser.add_argument('--work-return',type=float,default=1.)
    parser.add_argument('--refresh',type=int,default=0)
    parser.add_argument('--target',type=float,default=.65)
    parser.add_argument('--fresh',action='store_true')
    parser.add_argument('--direct-refill',action='store_true',
                        help="Compare the original DFG refill circuit at the same common loss")
    parser.add_argument('--summarize',action='store_true',
                        help="Summarize prior shared-matrix runs and project their recurring energy")
    a = parser.parse_args()
    if a.summarize:
        write_projection_summary()
        sys.exit(0)
    options = dict(tap=a.tap, amp_efficiency=a.amp_efficiency, common_loss_db=a.common_loss_db,
                   work_return=a.work_return, refresh=a.refresh)
    r = run(a.seed,a.calls,options,a.target,a.fresh,a.direct_refill)
    label = 'tap-readout-control' if a.direct_refill else 'tap-readout'
    name=(f'{label}-n64-{"fresh" if a.fresh else "same"}{a.calls}-seed{a.seed}-'
          f'tap{a.tap:g}-loss{a.common_loss_db:g}-work{a.work_return:g}-'
          f'eff{a.amp_efficiency:g}-refresh{a.refresh}-eta{a.target:g}.json')
    (HERE/name).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
