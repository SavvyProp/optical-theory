"""Atomically publish timing and current optical measurements within long residence replays."""
import json,math,os
from datetime import datetime,timezone
from pathlib import Path
import numpy as np

def report(step,total,records,seed):
    name=os.environ.get('MVM_MODES_CASE')
    if not name or (step!=1 and step%8):return
    path=Path(__file__).resolve().parent/'running-residence.json';out=[]
    for rr in records:
        if not rr:continue
        den=sum(x['den'] for x in rr);e=sum(x['num'] for x in rr)
        out.append(dict(in_slot_full_rms=math.sqrt(e/den),full_3T_rms=math.sqrt((e+sum(x.get('outside',0.) for x in rr))/den),
                    min_local_gain_db=min(float(np.min(x.get('gain',x.get('local_gains')))) for x in rr)))
    d=dict(case=name,seed=seed,completed_vectors_per_stream=step,planned_vectors_per_stream=total,
           current_stages=out,complete=False,utc=datetime.now(timezone.utc).isoformat())
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(d,allow_nan=False));tmp.replace(path)
