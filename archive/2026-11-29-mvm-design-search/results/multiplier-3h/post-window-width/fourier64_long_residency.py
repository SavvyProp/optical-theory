"""Summarize loaded Fourier MVM trials using physically interleaved DFG pump packets."""

import json
from math import ceil, sqrt
from pathlib import Path


HERE = Path(__file__).resolve().parent


def summarize(path):
    record = json.loads(path.read_text())
    calls = record['calls']
    costs = record['actual_each_stage_fj']
    gains = [stage[0] for stage in record['each_stage_heldout_gain_db_quantiles']]
    error = record['native_two_stage_weighted_rms']
    quarter = record['per_column_group_error'][-(calls // 4):]
    summary = dict(
        source=path.name, topology=record['topology'], seed=record['seed'],
        independent_vectors_per_stream=calls, streams=record['independent_streams'],
        dfg_packets=record['dfg_pump_histories'], nominal_gain_db=record['db'],
        trims_db=record['gain_margin_db'], wall_fj_per_mac_by_stage=costs,
        wall_pj_per_vector_by_stage=[c * record['n']**2 / 1000 for c in costs],
        min_projected_gain_db_by_stage=gains, two_stage_field_rms=error,
        final_quarter_group_rms=sqrt(sum(x*x for x in quarter)/len(quarter)),
        meets_two_stage_rms_and_sampled_gain=(error < .10 and min(gains) >= 0),
    )
    if record['topology'] == 'weights':
        period = record['weight_reseed']
        loops = record['weight_loops']
        fields = [v['working_mask_relative_rms_per_vector'] for v in loops]
        within_threshold = [max(pair) <= .05 for pair in zip(*fields)]
        summary.update(
            weight_power_tap=record['weight_tap'], reseed_every_vectors=period,
            weight_loads_per_stream=(ceil(calls/period) if period else 1),
            useful_macs_per_matrix_per_stream=calls * record['n']**2,
            first_over_5pct_mask_read_by_stage=[
                next((j for j, e in enumerate(samples, 1) if e > .05), None)
                for samples in fields],
            final_mask_rms_by_stage=[v[-1] for v in fields],
            maximum_mask_rms_by_stage=[max(v) for v in fields],
            calls_with_both_masks_within_five_pct=sum(within_threshold),
            initial_consecutive_calls_with_both_masks_within_five_pct=next(
                (j for j, ok in enumerate(within_threshold) if not ok), calls),
            cold_seed_wall_fj_per_mac_by_stage=[v['seed_wall_fj_mac'] for v in loops],
            bypass_amplifier_wall_fj_per_mac_by_stage=[v['gain_wall_fj_mac'] for v in loops],
        )
    return summary


if __name__ == '__main__':
    records = [summarize(path) for path in sorted(HERE.glob('tap-system-*-dfgpumps2*.json'))]
    records = [r for r in records if r['independent_vectors_per_stream'] >= 256]
    result = dict(
        scope="64x64 native Fourier MVM with eight compute guides, five DFG encounters per "
              "input, and two alternated physical DFG pump packets sharing one DFG guide. "
              "The three streams are independent realizations of the same 1 Gvector/s circuit. "
              "One cold vector pass is charged for each full mask load. A reseed uses the same "
              "matrix. Coherent controls inject a calibrated refill mask on every later read. "
              "No cost for external calibration, signal launch, reference generation beyond "
              "assumed optical delivery efficiency, or pump-amplifier standby is included.",
        mask_threshold="A 5% bank-field RMS is a separate lifetime diagnostic. It does not "
                       "certify multiplication fidelity or amplifier gain for an input.",
        final_quarter="Unweighted RMS of the reported per-call relative field RMS over the "
                      "last quarter of input calls; whole-train error is reference-energy weighted.",
        records=records,
    )
    (HERE / 'fourier64-long-residency.json').write_text(json.dumps(result, indent=2) + '\n')
