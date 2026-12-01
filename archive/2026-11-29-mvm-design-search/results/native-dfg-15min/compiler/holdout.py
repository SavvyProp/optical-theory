"""Frozen settings on two tuning seeds and two new independent matrix pairs."""
import json
from pathlib import Path
from handoff import simulate
with Path(__file__).with_suffix('.jsonl').open('w') as f:
    for trim in ((.26,.29),(.33,.39)):
        for seed in (9026,9283,101,36117):
            r=simulate(seed,4.,False,calls=96,margin=trim)
            r['matrix_pair_held_out']=seed in (9026,9283)
            f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
