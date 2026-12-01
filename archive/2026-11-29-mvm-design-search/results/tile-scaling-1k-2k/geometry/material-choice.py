"""Co-design the F132/radix-six return using the compiled dispersive pump cost."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
FABRIC = HERE.parents[1] / 'spatial-awgr-4h' / 'fabric'
sys.path.insert(0, str(FABRIC))
import joint_coupon_search as joint
from bus_material import build, cold, exact_native, parasite_bound, pump_profile, strength, walks
from joint_replay import expanded_phase
from return_lp import synthesize_lp
from stationary_returns import SHAPES


def archived_recipes():
    recipes = set()
    for name in ('joint-low-pitch', 'joint-width-ports', 'joint-wide-guards'):
        for group in json.loads((FABRIC / (name + '.json')).read_text()).values():
            for r in group['finalists']:
                recipes.add((r['geometry_index'], r['reverse'], r['coupon']['length_mm'], r['coupon']['segments']))
    # Also shorten the native interaction to reduce per-lap loss and edge walk.
    for idx, flip in sorted({s[:2] for s in recipes}):
        for mm in (.75, 1., 1.25, 1.5, 1.75):
            recipes.add((idx, flip, mm, 1))
    return sorted(recipes)


def active_card(recipe, pitch, F=132, visits=22):
    idx, flip, mm, j = recipe
    shape = SHAPES[idx]
    geo = replace(build(shape, mm, j, .65, .5, 1., .12, reverse=flip), native_mux_db=0.,
                  reset_high_db=.18, reset_fraction_error=.02 if j > 1 else 0.)
    tp, ti = walks(geo)
    f = (np.arange(F) - (F - 1) / 2) * pitch / 1000
    z = (tp * f[None, :] + (tp - ti) * f[:, None]) / j
    if np.max(np.abs(z)) >= .95:
        return None
    spurious = parasite_bound(shape, mm / j, 2 * max(f))
    if spurious > .1:
        return None
    error = float(np.max(np.abs(exact_native(shape, mm / j, F, pitch, flip) - np.sinc(z))))
    if error > .18:
        return None
    surface = np.sinc(z) * np.mean(pump_profile(geo) * np.exp(
        2j * np.pi * z[..., None] * geo.reset_fraction_error * np.arange(j)), axis=-1)
    raw = strength(geo, pitch) / np.mean(1 / abs(surface) ** 2)
    loss = cold(geo)[0]
    card = dict(coupon=asdict(geo), geometry_index=idx, reverse=flip, weakest_field=float(abs(surface).min()),
                raw_uniform_slope_per_pJ=raw, net_after_native_visits_slope_per_pJ=raw * 10 ** (-loss * visits / 10),
                native_guide_db_per_visit=loss, exact_vs_linear_max_amplitude=error, unwanted_SH_field_upper=spurious)
    return geo, card


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('pitch', type=float)
    arg.add_argument('clock', type=float)
    arg.add_argument('--teeth',type=int,default=132)
    arg.add_argument('--radix',type=int,default=6)
    opt = arg.parse_args()
    if opt.teeth % opt.radix:arg.error('Choose a complete local Fourier basis.')
    p, clock, F, V = opt.pitch, opt.clock, opt.teeth, opt.teeth//opt.radix
    recipes = archived_recipes()
    pool = []
    usable = 0
    for recipe in recipes:
        active = active_card(recipe, p, F, V)
        if active is None:
            continue
        d, card = active
        usable += 1
        for multi in (False, True):
            r = synthesize_lp(*recipe, F, p, clock, 9., multi, support_ratio=5.2)
            if not r or r['minimum_length_among_active_segments_mm'] < .08:
                continue
            expanded, residual = expanded_phase(d, r, F, p)
            xloss = .01 * (len(r['width_segments']) + 1) + .015 * (r['etch_tiers'] - 1)
            with patch.object(joint, 'higher_coeff', lambda _: expanded):
                mean, peak = joint.weak_cost(F, p, V, d, r)
            gross = strength(d, p) * 10 ** (-(cold(d)[0] + xloss) * V / 10)
            row = dict(teeth=F, pitch=p, visits=V, clock=clock, gate_mm=9., support_ratio=5.2,
                       card=card, extra_return_db=xloss, **{'return': r},
                       expanded_fit_residual_rad=residual, passively_derated_physical_slope_per_pj=gross)
            pool.append((mean, peak, row, d, expanded))
    if not pool:
        raise ValueError('No physically resolved return from recipe set')
    # Qualify both low-power and low-peak objectives before accepting one return.
    a = sorted(range(len(pool)), key=lambda k:pool[k][0] / pool[k][2]['passively_derated_physical_slope_per_pj'])
    b = sorted(range(len(pool)), key=lambda k:pool[k][1])
    c = sorted(range(len(pool)), key=lambda k:pool[k][0] / pool[k][2]['card']['weakest_field'] ** 2)
    single = [k for k in a if pool[k][3].segments == 1 and pool[k][1] <= 1.55]
    finalists = sorted(set(a[:8] + b[:8] + c[:8] + single[:20]))
    final = []
    for k in finalists:
        _, _, row, d, expanded = pool[k]
        with patch.object(joint, 'higher_coeff', lambda _: expanded):
            mean, peak = joint.weak_cost(F, p, V, d, row['return'], full=True)
        tp, ti = walks(d)
        row.update(active_table_size=len(SHAPES), explored_active_recipes=len(recipes), active_finalists=usable,
                   solved_routes=len(pool), full_dispersive_checks=len(finalists), dispersive_mean_cost=mean,
                   dispersive_worst_inverse_column_power=peak,
                   active_pump_walk_ps_per_section=tp / d.segments,
                   active_idler_walk_ps_per_section=ti / d.segments,
                   native_max_mismatch_cycles_per_section=(F - 1) * p / 2000 * (abs(tp) + abs(tp-ti)) / d.segments,
                   effective_uniform_dispersive_slope_per_pj=row['passively_derated_physical_slope_per_pj'] / mean)
        final.append(row)
    for label, key in [('energy', lambda v: -v['effective_uniform_dispersive_slope_per_pj']),
                       ('peak', lambda v: v['dispersive_mean_cost'] * v['dispersive_worst_inverse_column_power'] /
                                        (v['card']['weakest_field'] ** 2 * 10 ** (-(v['card']['native_guide_db_per_visit'] + v['extra_return_db']) * V / 10)))]:
        winner = min(final, key=key)
        out = HERE / f'material-F{F}-p{p:g}-t{clock:g}-{label}.json'
        out.write_text(json.dumps(winner, indent=2) + '\n')
        print(out.name, 'mean cost', winner['dispersive_mean_cost'], 'worst column', winner['dispersive_worst_inverse_column_power'],
              'net', winner['effective_uniform_dispersive_slope_per_pj'], flush=True)
    singles = [r for r in final if r['card']['coupon']['segments'] == 1 and r['dispersive_worst_inverse_column_power'] <= 1.5]
    singles.sort(key=lambda r: (-r['effective_uniform_dispersive_slope_per_pj'],
                                r['native_max_mismatch_cycles_per_section'], max(r['expanded_fit_residual_rad'])))
    if singles:
        winner = singles[0]
        keys = ('effective_uniform_dispersive_slope_per_pj','dispersive_worst_inverse_column_power',
                'native_max_mismatch_cycles_per_section','expanded_fit_residual_rad','active_pump_walk_ps_per_section',
                'active_idler_walk_ps_per_section')
        winner = dict(winner, single_section_shortlist=[dict(geometry_index=row['card']['geometry_index'],
            length_mm=row['card']['coupon']['length_mm'], **{k:row[k] for k in keys}) for row in singles[:6]])
        out = HERE / f'material-F{F}-p{p:g}-t{clock:g}-single.json'
        out.write_text(json.dumps(winner, indent=2) + '\n')
        print(out.name, 'mm', winner['card']['coupon']['length_mm'], 'worst column', winner['dispersive_worst_inverse_column_power'],
              'net', winner['effective_uniform_dispersive_slope_per_pj'], flush=True)


if __name__ == '__main__':
    main()
