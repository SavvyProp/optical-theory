"""Sensitivity with more optical amplifier headroom on the weakest transfer."""
import json
from pathlib import Path
from handoff import simulate
with Path(__file__).with_suffix('.jsonl').open('w') as f:
    for seed in (9026,9283,101,36117):
        r=simulate(seed,4.,False,calls=96,margin=(.34,.61),gain_db=28.5)
        f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
