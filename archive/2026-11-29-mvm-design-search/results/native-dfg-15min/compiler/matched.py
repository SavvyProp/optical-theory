"""Matched-port brightness and physical margin study for direct native DFG."""
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'loaded'))
from study import evaluate

def cfg(seed,**changes):
    args=dict(B=4, db=29., br=180000, sl=.032, seed=seed, calls=96, streams=3,
            up=6, loss=1.08, u=.80, iters=8, steps=4, margin=.16, period=1200,
            spontaneous=1, output_db=1., isolation_db=40., bleed_phase=.10,
            compensate=1, return_jitter=.01, reset=24,
            lap_extra_db=.2, facet_isolation_db=40., facet_drift=.03)
    args.update(changes)
    return args

if __name__=='__main__':
    out=HERE/'matched.jsonl'
    with out.open('w') as f:
        for label,changes in (
            ('matched',{}),('matched_loss_low',dict(lap_extra_db=0.)),
            ('matched_loss_high',dict(lap_extra_db=.5)),
            ('matched_archive_slope',dict(sl=.008)),
            ('half_slope',dict(sl=.016)),
            ('long_reuse',dict(reset=96))):
            for seed in (101,36117):
                row=evaluate(**cfg(seed,**changes))
                row['label']=label
                f.write(json.dumps(row,allow_nan=False)+'\n')
                f.flush()
