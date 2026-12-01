"""Freeze distinct proposals before independent two-layer and hotspot replays."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from datetime import datetime,timezone
import argparse,csv,json
from pathlib import Path
import numpy as np

from cascade import Candidate,evaluate
from finite_prior import reference

HERE=Path(__file__).resolve().parent

def select(prefix,source):
    sources=[(HERE/'finite-prior.csv','evolution'),(HERE/'variants/trials.csv','variant')]
    if source: sources += [(HERE/source,'brightness-evolution')]
    candidates=[]
    for f,tag in sources:
        if not f.exists():continue
        with f.open() as body:
            for row in csv.DictReader(body):
                if row['error'] or row.get('stress')!='dense' or row.get('case','') not in ('brightness','two-front',''):continue
                c=Candidate(**json.loads(row['settings']))
                candidates.append((row,c,tag))
    def merit(entry,accuracy=.205,peak=10.,pen=70):
        r=entry[0]
        return (float(r['sum_fj_mac'])+pen*max(0.,float(r['rms2'])-accuracy)+
                9*max(0.,.02-float(r['gain']))+2*max(0.,float(r['peak'])-peak))
    rules=[('standard',lambda c:c.brightness==500000 and c.front_first_fraction==1,
            lambda x:merit(x)),('higher-brightness',lambda c:c.brightness>500000 and c.front_first_fraction==1,
            lambda x:merit(x)),('precision',lambda c:True,lambda x:merit(x,.160,11.,150)),
           ('lower-peak',lambda c:True,lambda x:merit(x,.20,5.,90)),
           ('lower-brightness',lambda c:c.brightness<500000,lambda x:merit(x,.19,8.5,90))]
    chosen={};used=set()
    for name,pred,rank in rules:
        rows=[val for val in candidates if pred(val[1]) and json.dumps(asdict(val[1]),sort_keys=True) not in used]
        if not rows:continue
        r,c,tag=min(rows,key=rank)
        chosen[name]=dict(settings=asdict(c),source=tag,source_trial=r.get('trial',r.get('i')),selection_score=rank((r,c,tag)))
        used.add(json.dumps(asdict(c),sort_keys=True))
    return chosen

def assess(task):
    label,cfg,seed,calls,stress,dest,ref=task
    c=Candidate(**cfg)
    r=evaluate(c,seed,calls,stress,records=True)
    correction=r['matrix_field_scale_vs_40db']**2*r['mean_preemphasis_power']/1.019
    a_in=np.mean([s['input_amplifier']['supplied_fj_mac'] if s['input_amplifier'] else 0 for s in r['stages']])
    a_out=np.mean([s['output_restorer']['supplied_fj_mac'] for s in r['stages']])
    fee=float(a_in+a_out+ref*correction+.13706)
    stats=dict(label=label,seed=seed,calls=calls,stress=stress,brightness=c.brightness,
               matrix_price_proposal_fj_mac=ref*correction,input_psa_fj_mac=a_in,output_psa_fj_mac=a_out,
               system_price_proposal_fj_mac=fee,actual_peak_w=r['amplifier_peak_w'],
               first_field_rms=r['rms_1'],second_field_rms=r['rms_2'],worst_gain_db=r['min_local_gain_db'])
    r['measured_dfg_reference_price']=dict(reference_fj_at_40dB=ref,**stats)
    file=Path(dest)/f'{label}-{stress}-{seed}.json';temp=file.with_suffix('.tmp')
    temp.write_text(json.dumps(r,indent=1,allow_nan=False)+'\n');temp.replace(file)
    return stats

def main():
    a=argparse.ArgumentParser();a.add_argument('--panel',required=True);a.add_argument('--workers',type=int,default=2)
    a.add_argument('--source');a.add_argument('--cases',type=Path);a.add_argument('--no-stress',action='store_true')
    a.add_argument('--calls',type=int,default=20);a=a.parse_args()
    dest=HERE/a.panel;dest.mkdir(exist_ok=True)
    path=dest/'proposals.json';ref=float(np.median(list(reference().values())))
    if path.exists():chosen=json.loads(path.read_text())['cases']
    else:
        chosen=json.loads(a.cases.read_text()) if a.cases else select(a.panel,a.source)
        path.write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),reference_price=ref,cases=chosen),indent=2)+'\n')
    tests=[(346931,a.calls,'dense'),(923887,a.calls,'dense')]
    if not a.no_stress:tests.extend([(171071,min(a.calls,12),'focus'),(731109,min(a.calls,9),'single_coordinate')])
    tasks=((k,val['settings'],s,n,t,str(dest),ref) for k,val in chosen.items() for s,n,t in tests)
    with ProcessPoolExecutor(a.workers) as pool:
        results=list(pool.map(assess,tasks))
    with (dest/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,results[0].keys());w.writeheader();w.writerows(results)

if __name__=='__main__':main()
