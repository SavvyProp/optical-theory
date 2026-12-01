"""Optical-port area and loaded tests for compact, single-encounter DFG Fourier MVMs."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARCHIVE = ROOT / 'results/multiplier-3h'
sys.path[:0] = [str(ARCHIVE/'post-window-width'), str(ARCHIVE/'semantic/sfg'), str(ROOT/'models')]
from calibrated_return import ControlledBank
from fourier64_footprint import GEOMETRIES, C_MM_PS, GROUP_INDEX, delay_site
from integrated_native import Stage, case
from interleaved_loops import clearance_calendar
from inverse_program import COUPLING, PUMP_PHOTON_FJ
from multiplier_area import assess_floorplan
from ordinary_diagonals import layout, flow


def rotated(w, k, l, g, slope):
    """Move Fourier index zero to the last physical slot, preserving loss pre-emphasis."""
    segments = layout(w, k, l, g, slope)
    n = len(w)
    assert l == 1 and n % k == 0
    h = n // k
    slot = np.arange(h)
    scale = 10 ** ((.4 * slot + .5 * (h - 1 - slot)) / 20)
    canonical = np.concatenate([masks / scale[:, None] for masks, _ in segments])
    order = np.roll(np.arange(n), -1).reshape(k, h)
    return [(canonical[idx] * scale[:, None], [int(idx[-1])]) for idx in order]


def windows(n, k, edge_ps=1.5):
    t = (np.arange(20*n) + .5) * 40 / (20*n)
    leakage = np.arctan(.01)
    swing = np.pi / 2 - 2 * leakage
    rows = []
    for branch in range(k):
        shift = ((branch + 1) % k) * 40 / k
        if shift == 0:
            rows.append(np.ones_like(t))
            continue
        phi = (t + shift) % 40
        a = leakage + swing * ndtr((t - (40-shift)) * 2.563103 / edge_ps)
        b = leakage + swing * ndtr((phi - shift) * 2.563103 / edge_ps)
        rows.append(np.where(t < 40-shift, np.cos(a)*np.sin(b), np.sin(a)*np.cos(b))
                    * 10**(-.06/20))
    return np.asarray(rows)


def floor(n, k, issue_ps, coherent, geometry, stored_tone=True):
    g = GEOMETRIES[geometry]
    h = n // k
    timing = clearance_calendar(h, 40*(1+(h-1)/n), 12, period=issue_ps, db_cm=.03)
    mm = C_MM_PS/GROUP_INDEX
    def device(count, each):
        return dict(count=count, site_mm2_each=each, all_sites_mm2=count*each)
    loops = k if coherent else 0
    sites = {
        'SFG_and_DFG_guides': device(k+1, g.nonlinear_length_mm*g.nonlinear_site_width_mm),
        'switches_SFG_and_registers_guard_and_weight_flush': device(4*k+2*(k-1)+1+loops, g.gate_length_mm*g.gate_site_width_mm),
        'native_output_gain_die': device(1,g.soa_site_mm2),
        'triplexers': device(2*(k+1),g.wdm_site_mm2),
        'weight_mode_idler_and_read_tone_filters': device(loops+1+int(stored_tone),g.filter_site_mm2),
        'phase_trims_branch_and_return_circuits': device(k+loops+int(stored_tone),g.registration_site_mm2/3),
        'splitter_and_combiner_couplers': device(2*(k-1),g.tree_site_mm2/7),
        'coherent_input_couplers': device(loops+int(stored_tone),g.local_coupler_site_mm2),
        'guard_monitors_terminations': device(1,g.monitor_dump_guard_site_mm2),
    }
    def rail(count, length):
        return dict(copies=count, passive_mm_each=length, all_sites_mm2=count*delay_site(length,g.delay_track_pitch_mm,g.delay_inner_radius_mm))
    cold = issue_ps*mm-g.nonlinear_length_mm-3
    signal = timing['roundtrip_ps']*mm-g.nonlinear_length_mm-2*g.gate_length_mm
    delays = dict(native=rail(k,signal),idler=rail(k,signal-40/n*mm))
    if stored_tone:
        delays['dfg_tone']=rail(1,cold)
    if coherent:
        delays['SFG_weight_returns'] = rail(k,cold-g.gate_length_mm)
    for b in range(k):
        shift = ((b+1)%k)*40/k
        length = (2*shift+40)*mm if shift else 40*mm + 2*g.gate_length_mm
        delays[f'register_or_matched_bypass_{b}'] = rail(1,length)
    a = sum(x['all_sites_mm2'] for x in sites.values())
    d = sum(x['all_sites_mm2'] for x in delays.values())
    ledger = dict(devices=sites,passive_delays=delays,device_sites_mm2=a,passive_delay_sites_mm2=d,
        access_routing_and_separation_mm2=(g.routing_multiplier-1)*(a+d),
        photonic_allocation_including_bare_gain_dies_mm2=(a+d)*g.routing_multiplier)
    return dict(**assess_floorplan(ledger), ledger=ledger, issue_ps=issue_ps, calendar=timing)


class FixedCoupler(ControlledBank):
    """The fixed coupler applies its input splitting loss to cold as well as warm masks."""
    def __call__(self, d, target, c, slope, mode):
        cold = self.slot not in self.store or self.learn
        data, idler = super().__call__(d,target,c,slope,mode)
        if cold:
            extra = np.vdot(target,target).real * PUMP_PHOTON_FJ/(1000*self.ns) * self.u**2/(1-self.u**2)
            self.total[:2] += extra
        return data,idler


class CompactStage(Stage):
    def __init__(self,*args,return_coeff,weight_loss,fill_recovery=True,**kwargs):
        self.return_coeff=return_coeff
        self.weight_loss=weight_loss
        self.fill_recovery=fill_recovery
        super().__init__(*args,**kwargs)

    def bank(self,learn=False):
        b = FixedCoupler(self.n,self.l,self.up,self.weight_loss,str(self.return_coeff),.003,0.,0.,
                         np.random.default_rng(self.seed), controller='mean',learn=learn,known_delay=True)
        b.indices = self.indices
        return b

    def reset(self):
        super().reset()
        self.term.calendar=None
        self.term.leak=0.
        # Keep the two small signal transmissions as allocations for readout interfaces.
        # The DFG signal paths are single-pass. Only its pump comes round again.
        if not self.fill_recovery:
            self.term.ret=0.

    def before(self,x,fresh=False):
        cold = self.term.time == 0
        out = super().before(x,fresh)
        if cold:
            r=self.term.ret
            tone = self.u[0]/(COUPLING*np.sqrt(self.sl))
            self.term.charge += tone**2*PUMP_PHOTON_FJ/1000 * r*r/(1-r*r)
        return out


def run(a):
    n,k=a.width,a.branches
    if n%k or n<2 or k<1: raise ValueError('Width must be divisible by branch count')
    coherent = a.coupler>0
    stored_tone=not getattr(a,'fresh_tone',False)
    nominal = floor(n,k,a.period,coherent,'nominal',stored_tone)
    rng = np.random.default_rng(514)
    w = rng.normal(size=(n,n))+1j*rng.normal(size=(n,n))
    w /= np.linalg.norm(w,axis=1,keepdims=True)
    cols = np.eye(n)
    low,_,_ = flow(rotated(w,k,1,1.,1.),cols,1.,1.,np.ones(1),1.,'weak',guard=False)
    np.testing.assert_allclose(low.T,w,rtol=1e-10,atol=1e-10)
    window = windows(n,k)
    def factory(*args,**kwargs):
        return CompactStage(*args,**kwargs,return_coeff=a.coupler,weight_loss=a.weight_loss,
            fill_recovery=stored_tone,vector_period_ps=a.period,dfg_pump_histories=1,program_layout=rotated,
            branch_window_transmission=window,pump_return_loss_db=a.tone_loss)
    row=case(n,k,1,1,a.gain,a.brightness,a.slope,a.eta,.03,40.,.03,a.seed,a.profile,30.,30.,
             3.01,True,calls=a.calls,streams=a.streams,gain_margin_db=a.margins,stage_factory=factory,
             versions='fresh' if a.fresh else 'same',input_profile=a.inputs)
    energies=row['actual_each_stage_fj']
    gain=min(s[0] for s in row['each_stage_heldout_gain_db_quantiles'])
    return dict(settings={k:v for k,v in vars(a).items() if k!='out'},nominal=nominal,
      geometry_sensitivity_mm2={g:floor(n,k,a.period,coherent,g,stored_tone)['area_mm2'] for g in GEOMETRIES},
      basis_max_error=float(np.max(np.abs(low.T-w))),core_fj_mac=energies,worst_gain_db=gain,
      pair_rms=row['native_two_stage_weighted_rms'],area_mm2=nominal['area_mm2'],raw=row,
      assumptions='25 GHz, 40 ps native packet. Phase-trimmed passive couplers, calibrated flat filters, isolated output window. Nominal hybrid site budgets and 30% routing; excludes off-chip prepared sources, RF controls, drift servos and packaging. Supplied light including cold-coupler loss charged at 25% efficiency. Scalar loaded gain is sampled projection, not every-tooth worst case.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width',type=int,default=48);p.add_argument('--branches',type=int,default=3)
    p.add_argument('--period',type=float,default=1300);p.add_argument('--gain',type=float,default=26)
    p.add_argument('--brightness',type=float,default=180000);p.add_argument('--eta',type=float,default=.65)
    p.add_argument('--slope',type=float,default=4);p.add_argument('--seed',type=int,default=101)
    p.add_argument('--weight-loss',type=float,default=.3);p.add_argument('--tone-loss',type=float,default=.8)
    p.add_argument('--coupler',type=float,default=.72);p.add_argument('--margins',type=float,nargs=2,default=[.14,.22])
    p.add_argument('--calls',type=int,default=17);p.add_argument('--streams',type=int,default=3)
    p.add_argument('--profile',default='dense');p.add_argument('--inputs',default='signed_real')
    p.add_argument('--fresh-tone',action='store_true',help='Supply one read tone per vector and dump residual tone, removing its stored return.');p.add_argument('--fresh',action='store_true');p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); v=run(a); a.out.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
    print({k:v[k] for k in ('area_mm2','core_fj_mac','worst_gain_db','pair_rms')},flush=True)
