"""Nondominated same-width comparisons at equal workload and electrical ledger."""
import csv
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def cost(r):
    return (r['energy_fj_mac_range'][1],r['occupied_optical_mm2'],-r['tops'],r['matrix_nonlinear_guides'],
            r['first_rms_range'][1],r['two_stage_rms_range'][1],-min(.0,r['minimum_sampled_gain_db']))
def dominates(a,b):return all(x<=y for x,y in zip(a,b)) and any(x<y for x,y in zip(a,b))
def run():
    data=[x for x in json.loads((HERE/'comparison.json').read_text())['entries'] if x['workload'] in ('resident96','fresh') and x.get('matrix_nonlinear_guides') and x.get('source_within_archived_envelope',True)]
    rows=[]
    for x in data:
        key=x['n'],x['ledger'],x['workload'];other=[y for y in data if (y['n'],y['ledger'],y['workload'])==key]
        better=[y['architecture'] for y in other if dominates(cost(y),cost(x))]
        rows.append(dict(n=x['n'],workload=x['workload'],ledger=x['ledger'],architecture=x['architecture'],nondominated=not better,dominated_by=' | '.join(better),
                         upper_fj_per_mac=x['energy_fj_mac_range'][1],upper_pj_per_output=x['worst_electrical_pj_per_native_output'],
                         matrix_guides=x['matrix_nonlinear_guides'],real_TMAC_s_per_guide=x['TMAC_s_per_physical_matrix_guide'],
                         useful_MAC_per_matrix_guide_traversal=x.get('useful_mac_per_physical_matrix_guide_traversal'),cell_mm2=x['occupied_optical_mm2'],cell_TOPS=x['tops'],
                         TOPS_mm2=x['tops_per_occupied_mm2'],native_independent_real_weights_mm2=x['native_independent_real_coefficients_per_mm2'],
                         one_stage_RMS=x['first_rms_range'][1],two_stage_RMS=x['two_stage_rms_range'][1],minimum_local_gain_db=x['minimum_sampled_gain_db'],cohorts=x['cohort_count']))
    with (HERE/'pareto.csv').open('w',newline='') as fp:
        w=csv.DictWriter(fp,rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
