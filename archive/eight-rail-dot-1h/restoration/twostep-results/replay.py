"""Select and independently replay two-OPA output stages on the fixed port."""
import argparse,csv,json,itertools,sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import cascade
from amplifier import NativePSA
from twostep import output_pair


def target():
    return cascade.Candidate(loss_db=40.,input_gain_db=8.,input_length_mm=.82,output_length_mm=4.8,
        input_coupler=.54,output_coupler=.63,input_extra_db=0.,output_nominal_extra_db=.35,
        mask_boost_db=.62,input_feed_scale=1.13,output_feed_loading=1.3,
        input_cold_scale=1.02,guard_ps=2.,terminal_pad=12.,return_db=1.7,
        matrix_noise_factor=1.08,preemphasis=True)


def trial(job):
    cfg,seed,reads,kind,save=job
    base=target()
    pure=cfg.get('control',False)
    case=replace(base,output_nominal_extra_db=cfg.get('nominal_extra',base.output_nominal_extra_db),
        mask_boost_db=cfg.get('mask_db',base.mask_boost_db),eta=cfg.get('eta',base.eta),
        return_db=cfg.get('return_db',base.return_db))
    params=SimpleNamespace(**cfg)
    original=cascade.NativePSA
    def plant(p,seed):
        return output_pair(params,case,seed) if p.nominal_gain_db>18 else NativePSA(p,seed)
    if not pure:cascade.NativePSA=plant
    try:r=cascade.evaluate(case,seed,reads,kind,records=bool(save))
    finally:cascade.NativePSA=original
    a=[st['output_restorer'] for st in r['stages']]
    fronts=[st['input_amplifier']['supplied_fj_mac'] for st in r['stages']]
    cold=[[*q['loaded_gain_minimum_db']] for q in a] if not pure else [[None,None]]
    obs=np.min(np.array(cold),axis=0).tolist() if not pure else [None,None]
    amp=float(np.mean([v['supplied_fj_mac'] for v in a]))
    # Compare with the same finite dot matrix settings, with the frozen
    # tune-01 weight energy, and adjust only changes to finite mask amplitude.
    anchor=json.loads((HERE.parents[1]/'qualification/tune-01.json').read_text())
    matrix=float(np.mean([s['matrix_fj'] for s in anchor['stages']]))*10**((case.mask_boost_db-base.mask_boost_db)/10)
    other=float(np.mean([s['total_fj']-s['matrix_fj']-s['input_amp_fj']-s['output_amp_fj'] for s in anchor['stages']]))
    result=dict(seed=seed,reads=reads,kind=kind,cfg=json.dumps(cfg,sort_keys=True,separators=(',',':')),
        rms_1=r['rms_1'],rms_2=r['rms_2'],net_min_db=r['min_local_gain_db'],peak_w=r['amplifier_peak_w'],
        output_peak_w=max(v['actual_peak_w_per_guide'] for v in a),
        out_fj=amp,input_fj=float(np.mean(fronts)),projected_total=matrix+other+np.mean(fronts)+amp,
        loaded_first_min_db=obs[0],loaded_last_min_db=obs[1])
    if save:
        raw=dict(result=result,model=r)
        p=HERE/(save+'.json')
        p.write_text(json.dumps(raw,indent=1,allow_nan=False)+'\n')
    return result

def table(dst,tasks,workers):
    with ProcessPoolExecutor(workers) as p,dst.open('w') as f:
        w=None
        for r in p.map(trial,tasks):
            if w is None:w=csv.DictWriter(f,r.keys());w.writeheader()
            w.writerow(r);f.flush()

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['screen','validate'],required=True)
    p.add_argument('--workers',type=int,default=3);p=p.parse_args()
    if p.mode=='screen':
        configs=[{'control':True}]
        for d,l1,l2 in itertools.product([18.,20.,22.],[3.,5.,7.5],[1.6,2.,2.4,3.,3.8]):
            configs.append(dict(pair_first_db=d,pair_first_mm=l1,pair_last_mm=l2))
        for feed,mask,l2 in itertools.product([.8,1.1,1.4],[.5,.85],[2.,2.55,3.1]):
            configs.append(dict(pair_first_db=20.,pair_first_mm=5.8,pair_last_mm=l2,pair_last_feed=feed,mask_db=mask))
        tasks=[(c,881641,6,'dense',None) for c in configs];table(HERE/'screen.csv',tasks,p.workers)
    else:
        rows=[r for r in csv.DictReader((HERE/'screen.csv').open()) if 'control' not in r['cfg']]
        merit=lambda r:float(r['out_fj'])+45*max(0.,float(r['rms_1'])-.13)+55*max(0.,float(r['rms_2'])-.19)+5*max(0.,-.08-float(r['net_min_db']))
        top=min(rows,key=merit)
        fidelity=min(rows,key=lambda r:float(r['rms_2'])+float(r['out_fj'])*.002+max(0.,-.08-float(r['net_min_db']))*.06)
        picker=min(rows,key=lambda r:merit(r)+3.5*max(0.,float(r['output_peak_w'])-3.0))
        models={'baseline':{'control':True},'balanced':json.loads(top['cfg']),'precision':json.loads(fidelity['cfg']),'low-peak':json.loads(picker['cfg'])}
        (HERE/'frozen.json').write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),models=models),indent=2)+'\n')
        cases=[]
        for k,c in models.items():
            for seed,reads,kind in [(243751,20,'dense'),(573983,20,'dense'),(639571,10,'focus'),(863219,8,'single_coordinate')]:
                cases.append((c,seed,reads,kind,f'{k}-{seed}-{kind}'))
            if k=='balanced':
                cases.extend([(dict(c,eta=17.885),243751,12,'dense','eta-derated'),
                              (dict(c,return_db=3.3),243751,12,'dense','return-derated')])
        table(HERE/'validation.csv',cases,p.workers)
if __name__=='__main__':main()
