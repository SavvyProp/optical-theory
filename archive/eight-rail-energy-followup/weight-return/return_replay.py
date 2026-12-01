"""Use the archived 1024-wide type-II propagation and account for cold and resident pumps separately."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--rf', type=float, default=6)
parser.add_argument('--group', type=int, default=2)
parser.add_argument('--gain', type=float, default=52)
parser.add_argument('--bright', type=float, default=300000)
parser.add_argument('--row-mm', type=float, default=6.5)
parser.add_argument('--u', type=float, default=.84)
parser.add_argument('--tap', type=float, default=1)
parser.add_argument('--extra', type=float, default=0)
parser.add_argument('--seed', type=int, default=975209)
parser.add_argument('--calls', type=int, default=2)
parser.add_argument('--mask-db', type=float, default=-.1)
parser.add_argument('--challenge', choices=['dense','focus'], default='dense')
parser.add_argument('--partial-vacuum', action='store_true', help='Seed the partial-result mode and its passive return loss ports in the half-photon convention.')
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--fiber-db', type=float, default=1.08)
parser.add_argument('--insertion-db', type=float, default=0.0)
parser.add_argument('--switch-fill', action='store_true')
a = parser.parse_args()
input_power_transmission = 10**(-a.insertion_db/10)

folder = Path('archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation').resolve()
sys.path.insert(0, str(folder))
import type_ii_read as tile
import banked_star as bank
import inspect
import textwrap
def partial_vacuum_flow():
    # The historical noise model injects only signal-port fluctuations here.
    source = textwrap.dedent(inspect.getsource(bank.NativeBanks.flow))
    for before,after in (
        ("if c['source_vacuum'] and not training:s+=vac()",
         "if c['source_vacuum'] and not training:\n        s+=vac()\n        i+=self.partial_fluctuation(i)"),
        ("if c['source_vacuum']:s+=np.sqrt(1-self.ds**2)*vac()",
         "if c['source_vacuum']:\n                    s+=np.sqrt(1-self.ds**2)*vac()\n                    i+=np.sqrt(1-self.di**2)*self.partial_fluctuation(i)"),
        ("s=self.next_signal_slot(s)*self.last_ds;i*=self.last_di",
         "s=self.next_signal_slot(s)*self.last_ds;i*=self.last_di\n        if c['source_vacuum'] and not training:i+=np.sqrt(1-self.last_di**2)*self.partial_fluctuation(i)"),
    ):
        assert source.count(before)==1
        source=source.replace(before,after)
    namespace = {}
    exec(compile(source,'<partial-return vacuum sensitivity>','exec'),vars(bank),namespace)
    return namespace['flow']
options = json.loads((folder.parent/'rf9-selected-heldout-L2.json').read_text())['options']
options.update(rf_mm=a.rf, rf_group=a.group, bright=a.bright, gain=a.gain, cap=max(45,a.gain),
               calls=a.calls, seed=a.seed, opa_length=a.row_mm, mask_db=a.mask_db, challenge=a.challenge)
coupon = tile.Coupon(length_mm=.75, segments=1, native_db_cm=.5, high_db_cm=1., eta=5.6)
cost_records = []
class Material(tile.MaterialBanks):
    def __init__(self, config, weights, seed):
        cfg = dict(config, u_ret=a.u, pump_tap=a.tap, return_db=a.fiber_db+a.insertion_db)
        for key in ('lap_db','idler_db','last_signal_return_db','last_idler_return_db'):
            cfg[key] += a.extra
        super().__init__(cfg,weights,seed,coupon=coupon)
        self.partial_rng=np.random.default_rng(seed+73495)
        assert abs(self.slope-.000189)<1e-12
    def partial_fluctuation(self, field):
        sigma=self.norm*np.sqrt(self.FS/(4*self.bright))
        return sigma*(self.partial_rng.normal(size=field.shape)+1j*self.partial_rng.normal(size=field.shape))
if a.partial_vacuum:
    Material.flow=partial_vacuum_flow()

class Array(tile.wave.RestoredBank,Material):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.cost_record = {'cold_pj': None, 'refills_pj': [], 'onchip_initial_pj': self.total_launch_optical_pj}
        cost_records.append(self.cost_record)
    def lock_external_return(self, means):
        super().lock_external_return(means)
        moment = np.zeros(4)
        for mask, predicted in zip(self.pumps, means):
            if (self.fiber_GDD or self.c.get('pump_return_jitter_fs',0.) or self.c.get('external_gdd_drift_ps2',0.) or self.c.get('lock_return_phase')):
                predicted = np.fft.ifft(np.fft.fft(predicted,axis=-1)*self.static_fiber_h,axis=-1)
            moment[0] += np.vdot(mask, mask).real
            if self.c.get('clip_topup_to_window',False):
                mask=mask*self.pumpwin
                predicted=predicted*self.pumpwin
            moment[1] += np.vdot(mask, mask).real
            moment[2] += np.vdot(predicted,predicted).real
            moment[3] += np.vdot(mask,predicted).real
        self.cost_record['moments_pj']=(moment/(self.FS*.25*self.slope*a.tap)).tolist()
    def flow(self, x, ret, mean, rng, training=False):
        field, new, cost = super().flow(x,ret,mean,rng,training)
        if not training:
            if a.switch_fill and ret is None:
                cost['pump'] *= (1-a.u*a.u)
            cost['pump'] /= input_power_transmission
            if ret is None: self.cost_record['cold_pj'] = float(cost['pump'])
            else: self.cost_record['refills_pj'].append(float(cost['pump']))
        return field,new,cost
doc={'options':vars(a).copy(),'ledger':cost_records}
doc['options']['out']=a.out.name
try:
    with patch.object(tile.wave,'RestoredBank',Array):
        doc['result']=tile.wave.run(SimpleNamespace(**options))
except (ValueError, FloatingPointError, OverflowError) as e:
    doc['rejected']=str(e)
a.out.write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')
