"""Compare deterministic native-field predistortion at identical held-out loads."""
from dataclasses import replace
from datetime import datetime,timezone
import json
import time
from predistort import Config, Correction, HERE, run

def main():
    cfg=json.loads((HERE/'first-orthogonal-configs.json').read_text())
    output=HERE/'predistortion-pairs.jsonl'
    keys=set()
    if output.exists():
        keys={(r['label'],r['seed'],r['name'],r['kind']) for r in map(json.loads,output.read_text().splitlines())}
    cases=[('unfitted',Correction(epochs=0)),('scalar',Correction(fit='scalar',strength=1.,patterns=16)),
           ('row',Correction(fit='row',strength=.8,patterns=32)),
           ('partial-full',Correction(fit='full',strength=.7,patterns=32)),
           ('full',Correction(fit='full',strength=.8,patterns=512)),
           ('two-fit',Correction(fit='full',strength=.7,patterns=512,epochs=2))]
    with output.open('a',buffering=1) as fp:
        for seed in (975313,795113):
            for kind in ('dense','orthogonal'):
                for label,policy in cases:
                    for name,q in cfg.items():
                        if (label,seed,name,kind) in keys:continue
                        t=time.time()
                        c=Config(**q);c=replace(c,nsp=1.6,samples_per_tooth=5)
                        r=run(c,policy,seed,kind,96,1)
                        r.update(label=label,name=name,elapsed_s=time.time()-t,utc=datetime.now(timezone.utc).isoformat())
                        fp.write(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n')
if __name__=='__main__':main()
