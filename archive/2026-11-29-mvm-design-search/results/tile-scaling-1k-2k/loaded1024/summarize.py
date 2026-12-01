"""Collect complete field replays without substituting a different matrix size."""
import json
from pathlib import Path


def summarize(folder):
    rows = []
    for path in sorted(folder.glob('*.json')):
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or 'result' not in data:
            continue
        result = data['result']
        opts = data['options']
        geometry = result['physical_base_geometry']
        physical_teeth = result['physical_signal_teeth_per_mode']
        rows.append(dict(
            label=path.stem,
            logical_size=result['n'],
            rails=opts['rails'],
            logical_widths=opts.get('widths') or [result['logical_coordinates_per_mode']]*opts['rails'],
            signal_teeth_per_mode=physical_teeth,
            programmed_pump_addresses_per_guide=2*physical_teeth-1+2*result['config']['fit_guard'],
            awgr=geometry['maximum_physical_AWGR_radix'],
            dfg_guides=result['physical_DFG_sites'],
            output_restorers=result['restorer_sites'],
            period_ps=geometry['issue_ps'],
            visits=geometry['visits_per_guide'],
            tops=result['actual_TOPS'],
            area_mm2=result['occupied_optical_mm2'],
            tops_per_mm2=result['actual_TOPS']/result['occupied_optical_mm2'],
            calls=result['calls'],
            distinct_matrices_per_stage=result['distinct_matrices_per_stage'],
            state='fresh' if opts['fresh'] else 'resident',
            weight_residence=1 if opts['fresh'] else opts['resident'],
            pump_residence=result['opa']['reservoir_reads'],
            source_iq_bits=opts.get('bits',0) or None,
            dfg_slope_per_pj=opts['slope'],
            requested_db=opts['gain'],
            terminal_cap_db=opts.get('cap',31),
            seed=opts['seed'],
            probe=opts['probe'],
            layers=result['layers'],
        ))
    (folder/'summary.json').write_text(json.dumps(dict(cases=rows), indent=1, allow_nan=False)+'\n')


if __name__ == '__main__':
    summarize(Path(__file__).resolve().parent)
