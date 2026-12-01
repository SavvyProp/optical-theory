"""Wall-clock sampled parameter search with elite refinement, fresh matrix draws and live plan updates."""
import argparse
import datetime as dt
import json
import time
from pathlib import Path
import numpy as np
from packet import run, Packet
from crt import CRT

HERE=Path(__file__).resolve().parent

def objective(r):
    return r['fj_per_mac']+220*max(0,r['rms']-.105)+6*max(0,-.1-r['min_gain_db'])

def main():
    pa=argparse.ArgumentParser();pa.add_argument('--until',required=True);pa.add_argument('--name',default='adaptive');pa.add_argument('--plan',default='panels.json');a=pa.parse_args()
    end=dt.datetime.fromisoformat(a.until).timestamp();rng=np.random.default_rng(81287);elites={};i=0
    path=HERE/(a.name+'.jsonl');status=HERE/(a.name+'-status.json')
    # Resume after code iteration while retaining records as a separate named run.
    with path.open('a',buffering=1) as out:
        while time.time()<end:
            panels=json.loads((HERE/a.plan).read_text());key=list(panels)[i%len(panels)];plan=panels[key];base,axes=plan['base'],plan['axes'];c=dict(base)
            for k,vs in axes.items(): c[k]=vs[int(rng.integers(len(vs)))]
            elite=elites.setdefault(key,[])
            if len(elite)>=6 and rng.random()<.55:
                parent=elite[int(rng.integers(len(elite)))][1]
                for k in axes:
                    if rng.random()<.75: c[k]=parent[k]
            c['seed']=int(rng.integers(1,2**31));r=run(c,CRT if c.get('topology')=='crt' else Packet);d=dict(panel=key,utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),config=c,result=r)
            out.write(json.dumps(d,separators=(',',':'),allow_nan=False)+'\n');i+=1
            sig=lambda x:tuple(x[k] for k in axes)
            same=[j for j,(_,p) in enumerate(elite) if sig(p)==sig(c)]
            score=objective(r)
            if same:
                j=same[0];elite[j]=((elite[j][0]+score)/2,c)
            else: elite.append((score,c))
            elite.sort(key=lambda z:z[0]);del elite[8:]
            if i%24==0:
                tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=i,utc=d['utc'],best={k:v[0] for k,v in elites.items() if v}),indent=1)+'\n');tmp.replace(status)
    print(json.dumps(dict(finished=dt.datetime.now(dt.timezone.utc).isoformat(),trials=i)))

if __name__=='__main__':main()
