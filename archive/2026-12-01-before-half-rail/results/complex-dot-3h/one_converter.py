"""Tune the architecture with a passive input and just one output converter."""
import argparse
import json
from guide_search import HERE,save
from long_search import run_job


def compare(size,workers):
    base=json.loads((HERE/'systems/s512-0201.json').read_text())['design']
    base.update(size=size,front_db=0.,share_output=True,input_replay='butterfly',
                output_sections=1,output_split=0.,mask_trim_db=1.8)
    short=dict(seed=216913,calls=3,stages=1,workers=workers,nodes=12,iterations=4)
    rows=[]
    for i,(reuse,gain,length) in enumerate([(8,40,6.),(8,42,6.),(16,41,5.6)]):
        d={**base,'signal_reuse':reuse,'output_db':gain,'out_length':length}
        a=run_job(f'gainfit-passive-{size}-{i}',d,short)['stages'][0]
        g=a['stage_transfer']['min_gain_db']
        trim=max(-1.4,min(1.8,(.18-g)/.85))
        estimate=a['fj_per_cmac']+a['energy_fj_per_cmac']['matrix']*(10**(trim/10)-1)
        score=estimate*(1+14*max(0,a['optical_field']['fitted_rms']-.21))
        rows.append((score,{**d,'mask_trim_db':round(d['mask_trim_db']+trim,2)}))
    _,chosen=min(rows,key=lambda v:v[0])
    sim=dict(seed=917281+size,calls=12,stages=2,workers=workers,nodes=16,iterations=5,full_period=True)
    save(HERE/f'passive-{size}-request.json',dict(design=chosen,simulation=sim,
        scored_candidates=[dict(score=s,design=d) for s,d in rows]))
    run_job(f'passive-input-{size}',chosen,sim)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('size',type=int);p.add_argument('--workers',type=int,default=3)
    args=p.parse_args();compare(args.size,args.workers)
