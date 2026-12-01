"""One-stage independent-packet check with both traveling mode vacuum inputs."""
from pathlib import Path
import json
from crt import CRT
from packet import run
HERE=Path(__file__).resolve().parent
base=json.loads((HERE/'calibrated-star.json').read_text())['full 8-way input, design target']
with (HERE/'vacuum-ports.jsonl').open('w',buffering=1) as f:
    for seed in (73539,77153,31079):
        for iso in (40,25):
            for rep in ('normal','symmetric'):
                c=dict(base,seed=seed,isolation_db=iso,vac_rep=rep,calls=32,streams=2)
                r=run(c,CRT);f.write(json.dumps(dict(seed=seed,isolation_db=iso,representation=rep,result=r))+'\n')
