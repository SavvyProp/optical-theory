import json
from fwm_port import HERE,evaluate
with (HERE/'fwm-resolution.jsonl').open('w') as f:
    for epi,kind,c in [(1.,'dense','flat'),(1.,'aligned','quadratic'),(8.1923,'dense','flat')]:
        for n,k in [(360,24),(720,48)]:
            v=evaluate(epi,3,1.10,541 if kind=='dense' else 918,kind,c,samples=n,steps=k)
            f.write(json.dumps(v,allow_nan=False)+'\n');f.flush()
