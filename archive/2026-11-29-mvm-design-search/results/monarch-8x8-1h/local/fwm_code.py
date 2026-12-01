"""Fixed identical phase reference on both optical data ports, including rank-one stress."""
import json
from fwm_port import HERE,evaluate
with (HERE/'fwm-native-code.jsonl').open('w') as fh:
    for kind,seed in [('aligned',918),('dense',541),('identity',1799),('null',2560)]:
        for code in ('quadratic','random','flat'):
            for g,b,scale in ((29.,180000,1.10),(29.7,230000,1.07)):
                r=evaluate(1.,3,scale,seed,kind,code,g,b);fh.write(json.dumps(r,allow_nan=False)+'\n');fh.flush()
