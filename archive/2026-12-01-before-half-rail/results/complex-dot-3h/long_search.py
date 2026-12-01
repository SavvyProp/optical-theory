"""Use measured short replays to set the gain for a 96-vector shared-bus test."""
import argparse
from dataclasses import asdict
import json
import subprocess
import sys
from guide_search import HERE,save
from system_run import Design


def run_job(name,design,simulation):
    path=HERE/'validation'/f'{name}.json'
    if not path.exists():
        subprocess.run([sys.executable,'-B',str(HERE/'system_run.py'),'--design',json.dumps(design),
                        '--simulation',json.dumps(simulation),'--out',str(path)],check=True)
    return json.loads(path.read_text())


def search(workers):
    n=1024
    template=json.loads((HERE/'systems/s512-0201.json').read_text())['design']
    base={**asdict(Design()),**template,'size':n,'share_output':True,'mask_trim_db':2.4}
    proposals=[dict(signal_reuse=8,front_db=7.,output_db=37.),
               dict(signal_reuse=16,front_db=7.,output_db=38.),
               dict(signal_reuse=8,front_db=8.,front_length=1.15,output_db=39.)]
    short=dict(seed=941357,calls=3,stages=1,nodes=14,iterations=4,workers=workers)
    candidates=[]
    for i,changes in enumerate(proposals):
        d={**base,**changes}
        stage=run_job(f'gainfit-1024-{i}',d,short)['stages'][0]
        g=stage['stage_transfer']['min_gain_db']
        delta=max(-1.5,min(2.,(.23-g)/.85))
        estimate=stage['fj_per_cmac']+stage['energy_fj_per_cmac']['matrix']*(10**(delta/10)-1)
        score=estimate*(1+10*max(0.,stage['optical_field']['fitted_rms']-.215))
        candidates.append((score,d,g,delta))
    _,d,g,delta=min(candidates,key=lambda row:row[0])
    d={**d,'mask_trim_db':round(d['mask_trim_db']+delta,2)}
    second=run_job('gainfit-1024-adjusted',d,short)['stages'][0]
    gain=second['stage_transfer']['min_gain_db']
    if abs(gain-.23)>.13 and abs(delta)>.15:
        slope=max(.45,min(1.1,(gain-g)/delta))
        d['mask_trim_db']=round(d['mask_trim_db']+max(-.55,min(.55,(.23-gain)/slope)),2)
    validation=dict(seed=530729,calls=96,stages=2,nodes=16,iterations=5,workers=workers,
                    chunksize=8,full_period=True)
    save(HERE/'long1024-shared-request.json',dict(design=d,simulation=validation,
         selection=[dict(score=s,reuse=v['signal_reuse'],front_db=v['front_db'],output_db=v['output_db'],gain_db=g,trim_change_db=a) for s,v,g,a in candidates]))
    run_job('long96-1024-shared',d,validation)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=4)
    search(p.parse_args().workers)
