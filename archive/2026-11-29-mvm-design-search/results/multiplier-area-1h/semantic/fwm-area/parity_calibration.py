"""Recompile modal amplitudes against independently measured propagation and stress the holdout."""
from dataclasses import replace
import json
from area import HERE
from tagged_dfg import Setting
from parity_dfg import trial
from packed import append


if __name__=='__main__':
    out=HERE/'parity-calibration.jsonl';data=list(map(json.loads,(HERE/'parity-validation.jsonl').read_text().splitlines()))
    top=[min([r for r in data if r['config']['width']==n and r['config']['group']==k and r['config']['odd_power_leakage']==.0001],key=lambda r:r['full_packet_noisy_rms']+.15*max(0,-r['gain'])) for n in (32,64) for k in (1,4)]
    for row in top:
        s=replace(Setting(**{k:v for k,v in row['config'].items() if k in Setting.__dataclass_fields__}),passive_accumulator=True)
        for seed in (s.matrix_seed,42494):
            for imbalance,phase in ((.01,.03),(.05,.15),(.10,.40)):
                append(out,trial(replace(s,matrix_seed=seed),.0001,imbalance,phase,True))
