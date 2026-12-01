"""Return-loss crossover with matched archived 24-column matrix/read refresh intervals."""
import json,math
from pathlib import Path

HERE=Path(__file__).resolve().parent
def main():
    archive=HERE.parents[1]/'multiplier-area-1h/semantic/compact-fourier/readout-lifetime.json'
    baseline={m['seed']:m['core_fj_mac'] for m in json.loads(archive.read_text())['measurements']
              if m['read_tone_fill_interval']==24}
    out=[]
    for key in ('register_loaded','register_facets'):
        for line in (HERE/f'{key}.jsonl').read_text().splitlines():
            j=json.loads(line)
            if j['brightness']!=180000 or j['lap_extra_db']!=.2 or j['edge_ps']!=1.5:continue
            for stage,(B,C,F,A) in enumerate(zip(baseline[j['seed']],j['cold_weight_fj_mac'],
                                                j['refresh_weight_fj_mac'],j['amp_fj_mac'])):
                u=j['retained_amplitude'];K=j['calls'];budget=(K*(B-A)/C-1)/(K-1)
                if budget<0:continue
                r_req=(1-math.sqrt(budget))/u
                r_eff=(1-math.sqrt(F/C))/u
                if not 0<r_req<=1 or r_eff<=0:continue
                extra=-20*math.log10(r_eff)-j['return_loss_db']
                cap=-20*math.log10(r_req)-extra
                out.append(dict(stage=stage,seed=j['seed'],issue_ps=j['issue_period_ps'],
                    output_rejection_db=j['isolation_db'],facet_rejection_db=j['facet_isolation_db'],
                    archive_energy_fj_mac=B,dfg_energy_fj_mac=j['wall_fj_mac'][stage],
                    pair_rms=j['pair_rms'],tested_return_db=j['return_loss_db'],
                    local_depletion_and_waveform_equivalent_db=extra,
                    conditional_return_loss_crossover_db=cap))
    (HERE/'break_even.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
