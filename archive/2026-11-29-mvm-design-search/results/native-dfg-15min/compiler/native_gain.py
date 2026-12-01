import json
from pathlib import Path
from handoff import simulate
with Path(__file__).with_suffix('.jsonl').open('w') as f:
    for trim,pad in [((.26,.29),4.),((.31,.36),4.),((.27,.29),8.)]:
        for seed in (101,36117):
            r=simulate(seed,pad,False,calls=96,margin=trim)
            f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
