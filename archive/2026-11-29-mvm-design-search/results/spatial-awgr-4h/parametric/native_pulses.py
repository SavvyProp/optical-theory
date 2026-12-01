"""Compare physically identical ports with different orthogonal coordinates within the retained real comb subspace."""
import argparse
from itertools import product
import json
import numpy as np
from types import SimpleNamespace
from stationary_edge import HERE, OPA, setup, measure, pair_code, native_basis

def characterize(F,d,pitch,edge,rotation):
    paired=pair_code(F,'flat')
    sim=SimpleNamespace(k=F,hermitian=True,T=1000/pitch,logical_to_teeth=paired)
    B,p=native_basis(sim,d,edge,rotation);freq=np.arange(F)-(F-1)/2
    values=np.exp(2j*np.pi*np.outer((np.arange(16*F)+.5)/(16*F),freq))@paired@B
    rng=np.random.default_rng(336941);x=rng.uniform(-np.sqrt(3),np.sqrt(3),(192,d));wave=x@values.T
    peak=abs(wave).max(axis=1)**2/np.mean(abs(wave)**2,axis=1)
    # Signed bounded input. Complete period mean equals the number of coordinates.
    exact=np.argmax(np.sum(abs(values.real),axis=1))
    p.update(worst_signed_peak_to_average=float(np.sum(np.abs(values[exact].real))**2/d),
             worst_time_fraction=float((exact+.5)/(16*F)),random_uniform_peak_over_average_median_p95=np.quantile(peak,[.5,.95]).tolist())
    return p

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='native-pulse-tests')
    ap.add_argument('--calls',type=int,default=24);ap.add_argument('--cases',nargs='+',default=['random','legal-focus'])
    ap.add_argument('--ids',nargs='+',type=int,default=[3,2]);ap.add_argument('--seeds',nargs='+',type=int,default=[659309])
    ap.add_argument('--rotations',nargs='+',default=['unchanged','cardinal','guard-cardinal']);a=ap.parse_args()
    settings=json.loads((HERE/'direct-stationary-edge-settings.json').read_text())['cases']
    out=HERE/(a.name+'.jsonl');seen={tuple(r['id']) for r in map(json.loads,out.open())} if out.exists() else set()
    for seed,xid,probe,rot in product(a.seeds,a.ids,a.cases,a.rotations):
        key=(seed,xid,probe,rot);row=dict(id=key)
        if key in seen:continue
        q=settings[str(xid)];h,L,F,g,pitch=q['site'];d=q['d']
        try:
            cfg=dict(q['opts'],native_rotation=None if rot=='unchanged' else rot)
            c,geo=setup(h,L,F,g,pitch,'locked',opts=cfg)
            row['characterization']=characterize(F,d,pitch,q['edge'],cfg['native_rotation'])
            if probe=='worst-signed':
                c['focus_fraction']=row['characterization']['worst_time_fraction'];p='legal-focus'
            else:p=probe
            r=measure(c,geo,OPA(**q['o']),None,d,q['edge'],seed,a.calls,fit=q['fit'],probe=p)
            row['result']=r;json.dumps(row,allow_nan=False)
        except (ArithmeticError,ValueError) as exc:row['failure']=str(exc)
        with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
