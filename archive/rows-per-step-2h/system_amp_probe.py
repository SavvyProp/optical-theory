"""Screen gain allocation with physical front/back PSAs and a linear intermediate weight operator.

This is only a proposal generator for loaded full-array replay. The DFG energy
column scales an actual finite-array meter at a stated reference and gain sum.
"""
from dataclasses import replace
from itertools import product
import json
from pathlib import Path
import numpy as np
from system_replay import HERE, archive, FROZEN, amplifier_candidate
from cascade import evaluate

def main():
    rng=np.random.default_rng(273309)
    folder=HERE/'replay'
    path=folder/'amplifier-screen.jsonl'
    prior={row['id'] for row in map(json.loads,path.read_text().splitlines())} if path.exists() else set()
    work=[]
    for br, gain in [(500000,40),(125000,34),(31250,29)]:
        for df,k in [(0,0),(2,1),(4,-1),(-2,0)]:
            for front in [8.,10.,12.,14.,16.,18.]:
                length=max(.5,((front-9.5)*.07+.84)*(.85+.15*k))
                work.append(dict(brightness=br,gain=gain+df,front=front,
                     input_amp_length=round(length,3),input_feed=1.15,input_cold=1.025,
                     output_amp_length=round(4.8*(gain+df)/40.,3),mask_db=.55,gate_length=3,amp_guard=1))
    rng.shuffle(work)
    for i,v in enumerate(work):
        if i in prior:continue
        s=archive.System(**{**FROZEN,**v})
        p=replace(amplifier_candidate(s),mask_boost_db=s.mask_db,input_cold_scale=s.input_cold,
                  output_cold_scale=s.output_cold,matrix_noise_factor=s.noise_factor)
        row=dict(id=i,settings=v)
        for challenge in ('dense','coordinate-64'):
            test=evaluate(p,seed=663141,calls=3,challenge=challenge)
            row[challenge]={'errors':[test['rms_1'],test['rms_2']],
                            'min_gain':test['min_local_gain_db'],'amp_fj':test['mean_amplifier_fj_mac']}
        row['m64_natural_h2p5_matrix_proxy_fj']=7.87*10**((49.75-s.front-s.gain+s.mask_db-.68)/10)
        with path.open('a') as file:
            file.write(json.dumps(row,allow_nan=False)+'\n')

if __name__=='__main__':main()
