"""Break-even allowances at fixed 64-wide workload and the validated gain/brightness."""
import json,math
from pathlib import Path
HERE=Path(__file__).resolve().parent;OUT=HERE.parent
d=json.loads((OUT/'holdout-summary.json').read_text());r=d['spatial']['full 8-way input, design target']
mean=lambda a:sum(a)/len(a)
core=mean(r['fj_per_mac']);p=mean(r['pump_pj']);a=mean(r['soa_pj'])+mean(r['ase_pj'])
ref=8.93;scale=4.096;rate=1/.9
loss_limit=1.4+7*.15+10*math.log10((ref*scale-a)/p)
rows=[]
for target in (ref,10):
    pj=(target-core)*scale
    rows.append(dict(target_fj_mac=target,incremental_unpriced_pj_per_vector=pj,incremental_mw_at_900ps=pj*rate,allowance_pj_per_switch_pulse_at_18_pulses=pj/18))
out=dict(reference_pump_pj=p,reference_amp_plus_ase_pj=a,reference_core_fj_mac=core,reference_total_io_db=1.4,reference_per_lap_db=.15,
 weak_matched_core_crossover_db_ports_plus_seven_laps=loss_limit,maximum_lap_db_at_io={str(x):(loss_limit-x)/7 for x in (1.4,2.4,2.5,3.9)},overhead=rows,
 count_basis='18 independent 40 ps control pulses at eight signal exchanges, eight idler exchanges, one duplicated-input splice and one native shutter. Additional drives, recovery clocks and thermal control need their own budgets.',
 terminated_control_example={str(V):dict(energy_pj_per_pulse=V**2*40/50,fj_per_mac=18*V**2*40/50/4.096) for V in (1.,2.2)})
(OUT/'break-even.json').write_text(json.dumps(out,indent=2)+'\n')
