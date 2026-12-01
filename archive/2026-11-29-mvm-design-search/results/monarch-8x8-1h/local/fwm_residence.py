import json
from fwm_port import HERE,evaluate
with (HERE/'fwm-residence.jsonl').open('w') as f:
    for k,s,code in [('dense',541,'flat'),('aligned',918,'random')]:
        v=evaluate(1.,3,1.10,s,k,code,calls=96)
        f.write(json.dumps(v,allow_nan=False)+'\n');f.flush()
