"""Compare center-frequency calibration with distributed, pump-depleted bandwidth-limited propagation."""
import argparse,itertools,json,time
from pathlib import Path
import numpy as np
from crt import CRT,make_matrix
from packet import run
HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');a=p.parse_args()
    base=json.loads((HERE/'frozen.json').read_text())['coarse cooperative relative active fold']
    walks=[(0,0),(.15,0),(.30,.1),(.133,-2.08),(0.,-4.8)]
    pfast=list(itertools.product([None,4,16,32,64],walks,[.002,.015,.05],[0.,1.]))
    rng=np.random.default_rng(474);rng.shuffle(pfast)
    with (HERE/'distributed-trials.jsonl').open('w',buffering=1) as f:
        for margin,(wp,wi),ridge,comp in pfast:
            c=dict(base,seed=194963,steps=3,slices=6,walk_ps=wp,idler_walk_ps=wi,extra_pump_bins=(0 if margin is None else margin),ridge=ridge,outer_bins=3.,edge_comp=comp,distributed=True,calls=4,streams=2)
            m=CRT(c);m.program(make_matrix(np.random.default_rng(c['seed']),64,'dense'));peak=max(np.max(abs(w)) for w in m.pumps)
            if peak>2.:r={'skipped':True,'reason':'Incident peak normalized nonlinear coupling above 2 in this weak-program screen'}
            else:r=run(c,CRT)
            f.write(json.dumps({'config':c,'peak_g':peak,'result':r},allow_nan=False,separators=(',',':'))+'\n')
if __name__=='__main__':main()
