import json
from pathlib import Path
from handoff import simulate

if __name__=='__main__':
    with Path(__file__).with_suffix('.jsonl').open('w') as f:
        for db,trim,pad in [(29.,.16,4.),(29.,.22,4.),(28.5,.18,4.),(28.,.18,4.),(29.,.22,2.),(29.5,.18,4.)]:
            for seed in (101,36117):
                r=simulate(seed,pad,False,calls=96,reset=0,margin=trim,lap_extra=.2,up=8,gain_db=db)
                f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
