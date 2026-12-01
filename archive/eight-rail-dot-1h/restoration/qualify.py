"""Freeze candidate settings before applying independent datasets and stress cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path

from cascade import Candidate, evaluate

HERE=Path(__file__).resolve().parent
FIELDS=('sum_fj_mac','matrix_fj_mac','amp_fj_mac','rms_1','rms_2','min_gain_db','max_peak_w')

def run(task):
    label,cfg,seed,calls,kind,scenario,where=task
    c=Candidate(**cfg)
    if scenario=='integrator':
        c=replace(c,steps=6,slices=9,oversample=6)
    if scenario=='return3.3':
        c=replace(c,return_db=3.3)
    if scenario=='derate':
        c=replace(c,eta=17.885)
    if scenario=='noise2':
        c=replace(c,matrix_noise_factor=2.)
    if scenario=='fractional_loading':
        c=replace(c,output_feed_loading=c.output_feed_loading*.85,input_feed_scale=c.input_feed_scale*.85)
    r=evaluate(c,seed=seed,calls=calls,challenge=kind,records=True)
    matrix=5.03736*r['matrix_field_scale_vs_40db']**2*r['mean_preemphasis_power']
    stats=dict(sum_fj_mac=matrix+r['mean_amplifier_fj_mac'],matrix_fj_mac=matrix,
               amp_fj_mac=r['mean_amplifier_fj_mac'],rms_1=r['rms_1'],rms_2=r['rms_2'],
               min_gain_db=r['min_local_gain_db'],max_peak_w=r['amplifier_peak_w'])
    r.update(label=label,scenario=scenario,conditional_on_ideal_dot_operator=stats)
    p=Path(where)/f'{label}-{kind}-{seed}-{calls}-{scenario}.json'
    temp=p.with_suffix('.tmp');temp.write_text(json.dumps(r,indent=1)+'\n');temp.replace(p)
    return dict(label=label,seed=seed,calls=calls,challenge=kind,scenario=scenario,**stats)


def select(table):
    done=[r for r in table if r['challenge']=='dense' and not r['error'] and float(r['matrix_noise_factor'])==1.]
    rules={
      'energy':lambda r:float(r['sum_est_fj_mac'])+100*max(0.,float(r['rms_2'])-.205)+10*max(0.,float(r['rms_1'])-.135)+10*max(0.,-.05-float(r['min_local_gain_db']))+2*max(0.,float(r['peak_w'])-10.),
      'precision':lambda r:float(r['sum_est_fj_mac'])+150*max(0.,float(r['rms_2'])-.145)+12*max(0.,-.05-float(r['min_local_gain_db']))+max(0.,float(r['peak_w'])-8.),
      'peak':lambda r:float(r['sum_est_fj_mac'])+95*max(0.,float(r['rms_2'])-.185)+10*max(0.,-.04-float(r['min_local_gain_db']))+8*max(0.,float(r['peak_w'])-4.),
      'passive':lambda r:float(r['sum_est_fj_mac'])+100*max(0.,float(r['rms_2'])-.185)+10*max(0.,-.05-float(r['min_local_gain_db']))+max(0.,float(r['peak_w'])-9.)+1000*(json.loads(r['settings'])['input_gain_db']!=0),
    }
    out={}
    for k,rule in rules.items():
        r=min(done,key=rule)
        out[k]=dict(settings=json.loads(r['settings']),source_trial=r['index'])
    return out


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--panel',required=True)
    parser.add_argument('--source',default='adaptive.csv')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--mode',choices=['initial','deep'],default='initial')
    parser.add_argument('--extra',type=Path)
    args=parser.parse_args()
    dest=HERE/args.panel;dest.mkdir(exist_ok=True)
    proposal=dest/'proposals.json'
    if not proposal.exists():
        with (HERE/args.source).open() as f: rows=list(csv.DictReader(f))
        chosen=select(rows)
        if args.extra:
            chosen.update(json.loads(args.extra.read_text()))
        proposal.write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),cases=chosen,available_trials=len(rows)),indent=2)+'\n')
    else:
        chosen=json.loads(proposal.read_text())['cases']
    if args.mode=='initial':
        probes=[(744131,16,'dense','nominal'),(194203,12,'dense','nominal'),(614309,12,'focus','nominal'),
                (744131,12,'dense','integrator'),(744131,12,'dense','noise2')]
    else:
        probes=[(141503,32,'dense','nominal'),(569023,24,'dense','nominal'),(197031,24,'dense','nominal'),
                (184027,24,'focus','nominal'),(650299,12,'single_coordinate','nominal'),
                (569023,16,'dense','return3.3'),(569023,16,'dense','derate'),
                (569023,16,'dense','integrator'),(569023,16,'dense','noise2')]
    tasks=[(label,meta['settings'],seed,k,kind,var,str(dest)) for label,meta in chosen.items()
           for seed,k,kind,var in probes]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        records=list(workers.map(run,tasks))
    with (dest/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,records[0].keys());w.writeheader();w.writerows(records)

if __name__=='__main__':
    main()
