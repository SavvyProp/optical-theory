"""Collect complete causal-port validation panels without promoting selection rows."""

import json
from collections import defaultdict

from dark_auxiliary_fwm import HERE
from dark_auxiliary_search import save


def reduce(rows):
    def ranges(key):
        values=[r[key] for r in rows]
        return [min(values),max(values)]
    energy=[e for r in rows for e in r['core_stage_fj_mac']]
    condition=lambda r:r['full_two_stage_field_rms']<=.10 and r['sampled_minimum_local_gain_db']>=0
    return dict(panels=len(rows),joint_passes=sum(condition(r) for r in rows),
                all_panels_pass=all(condition(r) for r in rows),
                full_field_rms_range=ranges('full_two_stage_field_rms'),
                native_field_rms_range=ranges('native_two_stage_field_rms'),
                minimum_local_gain_db_range=ranges('sampled_minimum_local_gain_db'),
                core_fj_mac_range=[min(energy),max(energy)],
                area_mm2=rows[0]['area']['area_mm2'],first_panel_settings=rows[0]['settings'])


if __name__=='__main__':
    groups={}
    for name in ('holdout','new_holdout','small_holdout','unused_holdout','independent32','photon_holdout','margin14','margin17'):
        path=HERE/f'causal-port-{name}.json'
        if not path.exists():continue
        data=json.loads(path.read_text())
        if not data['complete']:continue
        grouped=defaultdict(list)
        for r in data['rows']:
            s=r['settings']
            k=f"width{s['width']}"
            if 'calibrate_pair' in s:k+=f"-pairCal-{s['calibrate_pair']}"
            grouped[k].append(r)
        for k,rows in grouped.items():
            groups[f'{name}/{k}']=dict(source=path.name,**reduce(rows))
    save(HERE/'causal-port-holdout-summary.json',dict(thresholds=dict(
             maximum_two_stage_full_wave_rms=.10,minimum_sampled_native_gain_db=0.,
             maximum_nominal_optical_area_strict_mm2=100.,preferred_strict_mm2=50.),
             scope="Each independent panel uses a fresh matrix pair and complex input columns. "
             "Six panels per frozen design comprise three independent seeds, each tested "
             "with real matrices and complex matrices. Training probes, bias electronics, "
             "fabrication and calibration overhead are excluded from the reported core energy.",
             groups=groups))
