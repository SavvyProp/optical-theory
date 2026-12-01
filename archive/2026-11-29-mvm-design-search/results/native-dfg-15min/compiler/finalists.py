"""Retest physically filtered handoff on long independent input bursts."""
import json
from pathlib import Path

from handoff import simulate

if __name__=='__main__':
    with Path(__file__).with_suffix('.jsonl').open('w') as f:
        for reset,extra,margin in [(0,.2,.34),(24,.2,.34),(0,0.,.34),(0,.5,.34),(0,.2,.46)]:
            for seed in (101,36117):
                r=simulate(seed,2.,False,calls=96,reset=reset,margin=margin,lap_extra=extra)
                f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
