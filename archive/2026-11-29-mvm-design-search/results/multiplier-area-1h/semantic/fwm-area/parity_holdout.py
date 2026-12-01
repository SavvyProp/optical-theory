"""Independent dense matrix families and sparse input probes at the exact sampled operating points."""
from dataclasses import replace
import json
from area import HERE
from tagged_dfg import Setting
from parity_dfg import trial
from packed import append


if __name__=='__main__':
    rows=[r for r in map(json.loads,(HERE/'passive-exact-replay.jsonl').read_text().splitlines()) if 'architecture' in r['config']]
    out=HERE/'parity-holdout.jsonl'
    for seed in (13877,66204,71357):
        for r in rows:
            s=Setting(**{k:v for k,v in r['config'].items() if k in Setting.__dataclass_fields__})
            for matrix,x in (('real_dense','uniform'),('complex_dense','uniform'),('real_dense','unit_one_hot'),('real_dense','equal_power_one_hot'),('rank_one','uniform')):
                append(out,trial(replace(s,matrix_seed=seed,waveform_seed=seed*5,matter_seed=seed*7,matrix_class=matrix,input_class=x),.0001))
