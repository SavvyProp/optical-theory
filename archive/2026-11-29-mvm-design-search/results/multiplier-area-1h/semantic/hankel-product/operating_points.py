"""Compare serial Hankel programming depths, drive and circulating brightness on new matrices."""
import json
from pathlib import Path
import time
from datetime import datetime
import numpy as np
from predistort import fit, evaluate, floor

here=Path(__file__).resolve().parent
end=datetime.fromisoformat(json.loads((here.parents[1]/'campaign.json').read_text())['deadline_utc']).timestamp()
log=here/'operating-points.jsonl'
for n,depth,seed,iters in [(16,14,117,100),(32,24,117,110),(32,26,159,120),(48,38,211,110),(64,48,163,105)]:
    if time.time()>end-210: break
    ws=np.random.default_rng(seed).normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    fits=[fit(w,depth,seed+701+b,iters,continuation=True) for b,w in enumerate(ws)]
    for mult,frac,r in [(.001,1,.075),(.02,1,.075),(.15,1,.075),(1.,1,.075),(.03,.65,.05),(.12,1.4,.10)]:
        if time.time()>=end-50: break
        rec=dict(n=n,depth=depth,seed=seed,power_scale=mult,conversion_fraction=frac,reference_w=r,
                 ideal_fits=[a[1] for a in fits],area_mm2=floor('nominal',550.)['area_mm2'])
        try:
            rec.update(evaluate([a[0] for a in fits],ws,seed,.008*n*mult,r,frac))
        except (ValueError,FloatingPointError,ArithmeticError) as exc:
            rec['error']=repr(exc)
        rec['finished_unix']=int(time.time())
        with log.open('a') as out: print(json.dumps(rec,allow_nan=False),file=out,flush=True)
