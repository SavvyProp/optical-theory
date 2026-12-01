"""Replay named architecture freezes through long independent optical cascades."""
from dataclasses import replace
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import time
from cascade import Config,HERE,test

def main():
    p=argparse.ArgumentParser()
    p.add_argument('configs',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--kinds',nargs='+',default=['dense','focused-signs','full-basis'])
    p.add_argument('--seeds',nargs='+',type=int,default=[930156])
    p.add_argument('--depth',type=int,default=6)
    p.add_argument('--calls',type=int,default=96)
    a=p.parse_args()
    done=set()
    if a.output.exists():
        for line in a.output.read_text().splitlines():
            d=json.loads(line);done.add((d['panel'],d['kind'],d['seed'],d['depth']))
    configs=json.loads(a.configs.read_text())
    with a.output.open('a',buffering=1) as f:
        for seed in a.seeds:
            for kind in a.kinds:
                for name,params in configs.items():
                    if (name,kind,seed,a.depth) in done:continue
                    start=time.time();r=dict(panel=name);c=Config(**params)
                    try:r.update(test(c,seed,kind,a.depth,a.calls))
                    except (ArithmeticError,ValueError) as error:
                        r.update(kind=kind,seed=seed,depth=a.depth,failed=str(error))
                    r['elapsed_s']=time.time()-start;r['utc']=datetime.now(timezone.utc).isoformat()
                    f.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
if __name__=='__main__':main()
