"""Search joint photon budget and amplifier length using the archived physical PSA model."""
import json
from dataclasses import replace
from itertools import product
import numpy as np
from system_replay import HERE, archive, FROZEN, amplifier_candidate
from cascade import evaluate

def main():
    dst=HERE/'replay/bright-amplifier-screen.jsonl'
    rng=np.random.default_rng(663141)
    prior={r['id'] for r in map(json.loads,dst.read_text().splitlines())} if dst.exists() else set()
    ls=[]
    for bright, extra, front, length_scale in product((500000,750000,1000000,1500000,2000000),(-1.,.5,2.),(8.,10.,11.5),(0.86,1.09)):
        ratio=bright/500000
        g=40+10*np.log10(ratio)+extra
        lin=.84*(front/9.5+.05)*length_scale/np.sqrt(ratio)
        lout=4.8*(g/40)*length_scale/np.sqrt(ratio)
        d=dict(brightness=bright,gain=float(g),front=front,input_amp_length=round(lin,3),
               output_amp_length=round(lout,3),mask_db=.67,input_feed=1.15,input_cold=1.036,
               gate_length=3.,amp_guard=1.)
        ls.append(d)
    rng.shuffle(ls)
    for i,d in enumerate(ls):
        if i in prior:continue
        s=archive.System(**{**FROZEN,**d})
        p=replace(amplifier_candidate(s),mask_boost_db=s.mask_db,input_cold_scale=s.input_cold,
                  output_cold_scale=s.output_cold,matrix_noise_factor=s.noise_factor)
        a=evaluate(p,seed=442813,calls=4,challenge='dense')
        row={'id':i,'system':d,'rms1':a['rms_1'],'rms2':a['rms_2'],'min_gain':a['min_local_gain_db'],
            'amp_fj':a['mean_amplifier_fj_mac'],
            'm32_h2p5_matrix_fj_proxy':12.85*10**((49.75-s.gain-s.front+s.mask_db-.68)/10)}
        with dst.open('a') as f:f.write(json.dumps(row)+'\n')
if __name__=='__main__':main()
