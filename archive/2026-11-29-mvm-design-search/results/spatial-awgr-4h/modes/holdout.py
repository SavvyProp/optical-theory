"""Replay frozen spatial native-port configurations at separate RNG seeds and resident read counts."""
import argparse
from dataclasses import asdict
import json
import time
import warnings
from pathlib import Path
from ring import Config,replay
from weak import HERE

def run(file,seeds,kinds,calls,streams,out):
    configs=json.loads(file.read_text())
    existing=set()
    if out.exists():
        for line in out.read_text().splitlines():
            row=json.loads(line);existing.add((row['panel'],row['seed'],row['kind'],row['calls'],row['streams']))
    with out.open('a',buffering=1) as f:
        for seed in seeds:
            for key,c in configs.items():
                for kind in kinds:
                    if (key,seed,kind,calls,streams) in existing:continue
                    t=time.time()
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore',RuntimeWarning)
                        r=replay(Config(**c),seed,calls,streams,kind)
                    row=dict(panel=key,seed=seed,kind=kind,calls=calls,streams=streams,**{k:v for k,v in r.items() if k not in ('seed','kind','calls','streams')},elapsed=time.time()-t)
                    f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
                    print(key,seed,[(round(s['fj_mac'],3),round(s['full_rms'],4),round(s['min_local_gain_db'],3)) for s in r.get('stages',[])],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('file',type=Path);p.add_argument('--seeds',nargs='+',type=int,default=[81711,492907])
    p.add_argument('--kinds',nargs='+',default=['dense']);p.add_argument('--calls',type=int,default=96);p.add_argument('--streams',type=int,default=2)
    p.add_argument('--output',required=True,type=Path);a=p.parse_args();run(a.file,a.seeds,a.kinds,a.calls,a.streams,a.output)
