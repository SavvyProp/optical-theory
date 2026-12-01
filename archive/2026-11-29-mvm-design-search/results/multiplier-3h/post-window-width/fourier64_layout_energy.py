"""Price the electrical controls for an explicit gate schedule on the 64 × 64 layout.

Read a loaded, two-pump-history circuit result. Optical pump and output gain
energies are already included. Extra driver and standby costs are assumptions.
"""
import argparse
import json
from math import ceil
from pathlib import Path


def edges_per_period(slots, high_slots):
    states = [slot in high_slots for slot in range(slots)]
    return sum(value != states[i - 1] for i, value in enumerate(states))


def band_gate_edges(calendar):
    # Input selects return on repeat visits. Output selects return before the
    # final visit. Both select their external/clear ports on every empty slot.
    slots = calendar['grid_slots']
    phase = [round(t * slots / 1000) % slots for t in calendar['visit_phases_ps']]
    assert len(set(phase)) == calendar['depth']
    return edges_per_period(slots, phase[1:]) + edges_per_period(slots, phase[:-1])


def price(path, edge_fj, trim_fj, fixed_mw, load_pj, program_pj):
    run = json.loads(path.read_text())
    if (run['n'], run['k'], run['tm'], run['topology']) != (64, 8, 5, 'weights'):
        raise ValueError(f'{path}: expected 8-branch, 5-visit width-64 tapped-weight layout')
    if run['dfg_pump_histories'] != 2:
        raise ValueError(f'{path}: expected two interleaved terminal pump packets')
    calls = run['calls']
    refresh = run.get('weight_reseed', 0) or calls
    loads = ceil(calls / refresh)
    branches = run['k']
    masks = branches * run['core_calendar']['depth']
    macs = run['n'] ** 2
    signal_gates = 2 * branches * band_gate_edges(run['core_calendar'])
    # Terminal native and idler bands plus its shared, switched pump path.
    terminal_gates = 3 * band_gate_edges(run['terminal_calendar'])
    guard_gate = 2
    register_edges = 4 * branches  # two MZIs per branch each switch and recover
    # One possible waveform pulses the seed selector once for each mask load.
    # Each slot is also allowed one new complex bypass setting per vector.
    weight_load_edges = 2 * masks * loads / calls
    edges = signal_gates + terminal_gates + guard_gate + register_edges + weight_load_edges
    fixed_pj = fixed_mw  # one vector per ns
    control_pj = ((edges * edge_fj + masks * trim_fj) / 1000
                  + fixed_pj + load_pj * loads / calls + program_pj / calls)
    stages = []
    for i, base in enumerate(run['actual_each_stage_fj']):
        rails = run['actual_stage_rails_fj'][i]
        weights = run['weight_loops'][i]
        assert abs(base - rails['weight'] - rails['terminal'] - rails['signal_amplifier']) < 1e-7
        assert abs(rails['weight'] - weights['seed_wall_fj_mac'] - weights['gain_wall_fj_mac']) < 1e-7
        total_pj = base * macs / 1000 + control_pj
        stages.append(dict(seed_fj_mac=weights['seed_wall_fj_mac'],
                           weight_bypass_gain_fj_mac=weights['gain_wall_fj_mac'],
                           fixed_tone_fj_mac=rails['terminal'],
                           output_amplifier_fj_mac=rails['signal_amplifier'],
                           core_pj_vector=base * macs / 1000,
                           additional_pj_vector_room_before_10=(10 - base) * macs / 1000,
                           scenario_total_pj_vector=total_pj,
                           scenario_total_fj_mac=total_pj * 1000 / macs))
    min_gain = min(g[0] for g in run['each_stage_heldout_gain_db_quantiles'])
    rms = run['native_two_stage_weighted_rms']
    return dict(input=path.name, useful_macs_per_vector=macs, calls=calls, bank_loads=loads,
                weight_power_tap=run.get('weight_tap', .25), two_stage_rms=rms,
                worst_sampled_gain_db=min_gain, within_sampled_gain_and_rms=min_gain>=0 and rms<.10,
                edges_per_vector=dict(sfg_signal=signal_gates, dfg_signal_and_pump=terminal_gates,
                                      input_guard=guard_gate, cyclic_registers=register_edges,
                                      weight_load=weight_load_edges),
                complex_slot_commands_per_vector=masks, electrical_assumptions=dict(
                    driver_fj_per_binary_edge=edge_fj, fj_per_complex_slot_command=trim_fj,
                    other_fixed_mw=fixed_mw, extra_pj_per_bank_load=load_pj,
                    extra_pj_per_new_matrix=program_pj),
                estimated_additional_pj_vector=control_pj, stages=stages)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='*', type=Path)
    parser.add_argument('--panel', action='store_true',
                        help='Summarize all finite-register circuit results in this directory.')
    parser.add_argument('--edge-fj', type=float, default=0.)
    parser.add_argument('--trim-fj', type=float, default=0.)
    parser.add_argument('--fixed-mw', type=float, default=0.)
    parser.add_argument('--load-pj', type=float, default=0.)
    parser.add_argument('--program-pj', type=float, default=0.)
    args = parser.parse_args()
    values = (args.edge_fj, args.trim_fj, args.fixed_mw, args.load_pj, args.program_pj)
    if min(values) < 0:
        parser.error('Electrical energy allowances must be nonnegative.')
    if args.panel:
        rows = []
        for path in sorted(Path(__file__).resolve().parent.glob('fourier64-reg-*.json')):
            r = json.loads(path.read_text())
            row = dict(source=path.name, topology=r['topology'], calls=r['calls'], seed=r['seed'],
                       gain_db=r['db'], margins_db=r['gain_margin_db'],
                       register_edge_ps=r['register']['edge_ps'],
                       sfg_return_loss_db=r['shared_path_loss_db'],
                       core_electrical_fj_mac=r['actual_each_stage_fj'],
                       aggregate_two_stage_field_rms=r['native_two_stage_weighted_rms'],
                       min_gain_db=min(g[0] for g in r['each_stage_heldout_gain_db_quantiles']))
            if r['topology'] == 'weights':
                row.update(weight_tap=r['weight_tap'], refresh_period=r['weight_reseed'],
                           mask_field_rms_maxima=[max(l['working_mask_relative_rms_per_vector'])
                                                  for l in r['weight_loops']])
                row['with_extra_control_costs'] = price(path, *values)
            rows.append(row)
        output = rows
    elif args.runs:
        output = [price(path, *values) for path in args.runs]
    else:
        parser.error('Provide at least one result file or --panel.')
    print(json.dumps(output, indent=2, allow_nan=False))
