"""Tune finite gain and precision for partial spectral sorters and mixed spectral/spatial codes."""
import argparse,json,time,datetime as dt
from pathlib import Path
import numpy as np
from crt import CRT
from packet import run
HERE=Path(__file__).resolve().parent
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--until',required=True);a=p.parse_args()
    rng=np.random.default_rng(572663);end=dt.datetime.fromisoformat(a.until).timestamp()
    base=json.loads((HERE/'star-final-a.json').read_text())['star intermediate']
    cases=[(8,1.4,.15),(8,2.5,.3),(8,3.9,.6),(4,2.4,.3),(2,2.4,.3),(1,2.4,.3),(1,2.4,.6),(2,2.4,.6)]
    elites={k:[] for k in cases};i=0
    with (HERE/'radix-trials.jsonl').open('w',buffering=1) as f:
        while time.time()<end:
            case=cases[i%len(cases)];i+=1;r,port,lap=case;elite=elites[case]
            c=dict(base,input_radix=r,port_db=port,lap_db=lap,seed=int(rng.integers(10**8)),calls=5,streams=2,slices=4,steps=3)
            axes={'gain_db':[24,25,26,27,27.5,28,28.5,29,29.5],'trim_db':[.25,.45,.65,.85,.95,1.1],'terminal_pad':[1,2,4,6],'ridge':[.0001,.003,.012,.025], 'bright':[150000,180000,220000]}
            for k,vs in axes.items():c[k]=elite[rng.integers(len(elite))][1][k] if elite and rng.random()<.55 else vs[int(rng.integers(len(vs)))]
            out=run(c,CRT);score=out['fj_per_mac']+270*max(0,out['rms']-.103)+9*max(0,.10-out['clean_min_gain_db'])
            elite.append((score,c));elite.sort(key=lambda x:x[0]);del elite[7:]
            f.write(json.dumps(dict(panel=f'radix {r}, port {port}, lap {lap}',config=c,result=out),allow_nan=False,separators=(',',':'))+'\n')
