"""Evaluate ring delays, then freeze representatives against component concentration."""
import csv,json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import datetime,timezone
from pathlib import Path
import argparse
from physics import RingBank,run

HERE=Path(__file__).resolve().parent

def do(job):
    b,seed,calls,kind,fraction,coord=job
    r=run(b,seed,calls,kind,fraction,coord)
    cal=r['calibration'];s,t=r['stages']
    return dict(bank=json.dumps(asdict(b),separators=(',',':')),seed=seed,calls=calls,kind=kind,fraction=fraction,coord=coord,
       first_rms=s['whole_field_rms'],second_rms=t['whole_field_rms'],first_min_gain=s['local_gain_min'],second_min_gain=t['local_gain_min'],
       worst_gain=min(s['local_gain_min'],t['local_gain_min']),first_target_par=s['target_peak_to_average'],
       first_target_w=s['target_precompiled_peak_w'],first_observed_peak_w=s['observed_native_peak_w'],
       first_over16=s['energy_fraction_over_16x_mean'],amplifier_peak_w=max(s['pump_peak_w'],t['pump_peak_w']),
       amplifiers_fj_mac=s['input_amp_fj_mac']+s['output_amp_fj_mac'],
       matrix_energy_ratio=r['extra_dfg_weight_ratio'],static_coder_rms=cal['constructor_rms'],
       delay_min_ps=cal['delay_range_ps'][0],delay_max_ps=cal['delay_range_ps'][1],
       clock_deskew_ps=cal['advance_ps'])

def write(path,tasks,workers):
    with ProcessPoolExecutor(workers) as ex,path.open('w') as f:
        writer=None
        for row in ex.map(do,tasks):
            if writer is None:writer=csv.DictWriter(f,fieldnames=row);writer.writeheader()
            writer.writerow(row);f.flush()

def bank(row):
    params=json.loads(row['bank']);params['delays_bins']=tuple(params['delays_bins']);return RingBank(**params)

def main():
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['screen','validate']);p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if a.mode=='screen':
        banks=[RingBank(())]
        for seq in [(4,),(7,),(10,),(4,8),(4,11),(6,12),(7,14),(4,8,16)]:
            for r in [.43,.618,.78]:banks.append(RingBank(seq,r))
        banks.extend([RingBank((),rail_mix=True),RingBank((4,),rail_mix=True),RingBank((7,),rail_mix=True),
                      RingBank((4,11),rail_mix=True),RingBank((7,14),rail_mix=True)])
        jobs=[(b,184283,4,stress,f,64) for b in banks for stress,f in [('dense',0.),('focus',.04),('focus',1.),('hidden',1.)]]
        write(HERE/'screen.csv',jobs,a.workers)
    else:
        data=list(csv.DictReader((HERE/'screen.csv').open()))
        scores={}
        for row in data:scores.setdefault(row['bank'],{})[row['kind']+row['fraction']]=row
        def rank(pts,kind):
            dense=pts['dense0.0'];focus=pts['focus1.0'];mixed=pts['focus0.04'];hidden=pts['hidden1.0']
            if kind=='hot':return float(focus['first_rms'])+float(dense['first_rms'])
            if kind=='mid':return float(mixed['second_rms'])+2*max(0.,float(dense['first_rms'])-.14)
            if kind=='physical':
                if min(json.loads(dense['bank'])['delays_bins'] or [0])<7:return 100.
                return float(mixed['first_rms'])+float(dense['first_rms'])
        chosen={'baseline':RingBank(()),'rail-only':RingBank((),rail_mix=True)}
        for typ in ['hot','mid','physical']:
            eligible=[rows for rows in scores.values() if json.loads(rows['dense0.0']['bank'])['delays_bins']]
            chosen[typ]=bank(min(eligible,key=lambda ss:rank(ss,typ))['dense0.0'])
        (HERE/'frozen.json').write_text(json.dumps(dict(frozen_utc=datetime.now(timezone.utc).isoformat(),
            banks={k:asdict(b) for k,b in chosen.items()}),indent=2)+'\n')
        cases=[]
        for b in dict.fromkeys(chosen.values()):
            for seed in [203249,695923]:
                cases.append((b,seed,8,'dense',0.,64))
                for e in [0.,.002,.005,.01,.02,.04,.08,.16,.4,1.]:
                    cases.append((b,seed,6,'focus',e,64))
                for kind,coord in [('focus',0),('focus',120),('focus-rail',64),('hidden',64)]:
                    cases.append((b,seed,6,kind,1.,coord))
        write(HERE/'validation.csv',cases,a.workers)
if __name__=='__main__':main()
