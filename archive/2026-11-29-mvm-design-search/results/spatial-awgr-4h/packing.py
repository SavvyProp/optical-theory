"""Find maximum aggregate throughput of different complete cells under a shared fixed area budget."""
from collections import Counter
import csv
from pathlib import Path
import json
import math
HERE=Path(__file__).resolve().parent

def solve(eligible,budget,scale):
    # The lightest occupied cell sets a small finite denominator. Branch-and-bound
    # uses the remaining area's best continuous density as an admissible bound.
    cells=[]
    for a in sorted(eligible,key=lambda a:(-a['tops']/a['occupied_optical_mm2'],a['energy_fj_mac_range'][-1])):
        area=a['occupied_optical_mm2']*scale
        if area>budget or any(x['area']<=area and x['tops']>=a['tops'] and x['energy']<=a['energy_fj_mac_range'][-1] for x in cells):continue
        cells.append(dict(name=a['architecture'],area=area,tops=a['tops'],energy=a['energy_fj_mac_range'][-1],n=a['n']))
    win=None
    def walk(start,left,tops,names,weighted):
        nonlocal win
        if names:
            score=(tops,-weighted/tops,left)
            if win is None or score>win[0]:win=score,names.copy()
        for j in range(start,len(cells)):
            c=cells[j]
            if win and tops+left*c['tops']/c['area']<win[0][0]-1e-10:break
            if c['area']<=left+1e-10:walk(j,left-c['area'],tops+c['tops'],names+[j],weighted+c['tops']*c['energy'])
    walk(0,budget,0.,[],0.)
    if not win:return None
    score,idx=win;names=Counter(cells[j]['name'] for j in idx)
    return dict(instance_count=len(idx),aggregate_tops=score[0],effective_tops_per_budget_mm2=score[0]/budget,
                average_operating_fj_per_mac=-score[1],unused_mm2=score[2],max_single_n_in_installation=max(cells[j]['n'] for j in idx),
                independent_cells=' | '.join(f'{n} × {label}' for label,n in names.items()))
def run():
    a=json.loads((HERE/'comparison.json').read_text())['entries'];rows=[]
    for ledger in dict.fromkeys(r['ledger'] for r in a):
        for work in ('resident96','fresh'):
            for one,two,gain in ((.10,.15,-.1),(.12,.18,-.25),(.15,.22,-.30)):
                eligible=[r for r in a if r.get('source_within_archived_envelope',True) and r['ledger']==ledger and r['workload']==work and r['first_rms_range'][1]<=one and r['two_stage_rms_range'][1]<=two and r['minimum_sampled_gain_db']>=gain]
                for budget in (50.,100.):
                    for scale in (1.,1.10,1.25):
                        row=solve(eligible,budget,scale)
                        if row:
                            widest=max(r['n'] for r in eligible if r['occupied_optical_mm2']*scale<=budget+1e-10)
                            rows.append(dict(budget_mm2=budget,area_multiplier=scale,ledger=ledger,workload=work,max_rms1=one,max_rms2=two,min_gain_db=gain,
                                  max_individual_matrix_n_of_any_eligible_design=widest,**row))
    with (HERE/'mixed-area.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':run()
