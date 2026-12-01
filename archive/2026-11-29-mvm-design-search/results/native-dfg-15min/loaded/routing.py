"""Separate cumulative passive attenuation from coherent polarization leakage."""
import datetime,itertools,json,sys,time
import numpy as np
from study import HERE,evaluate,logrow
lane=int(sys.argv[1])
dl=datetime.datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
B=(2,4,8)[lane]; out=f'routing-{B}.jsonl'
def test(extra,facet,drift,off=.7,seed=101,db=29.,br=130000,sl=.032,p=40.,pp=.1,up=6):
    if time.time()>=dl:sys.exit()
    start=time.time()
    try:
        r=evaluate(B,db,br,sl,seed,24,3,up,{2:2.1,4:1.08,8:.923}[B],.8,10,4,.10,None,1,1.,p,pp,1,.01,24,extra,facet,drift,off)
    except (FloatingPointError,ValueError,OverflowError) as e:
        r=dict(branches=B,seed=seed,lap_extra_db=extra,facet_isolation_db=facet,facet_drift=drift,facet_offset=off,error=str(e))
    r.update(elapsed_s=time.time()-start,finished_unix=time.time());logrow(r,out)
    print(B,extra,facet,drift,off,seed,r.get('pair_rms'),r.get('wall_fj_mac'),flush=True)
for e in (.2,.5,.1,.75,1.):
    for seed in (101,36117):test(e,300.,0.,seed=seed)
for e,f,drift in [(.2,40,.01),(.2,40,.10),(.2,35,.05),(.2,30,.05),(.2,20,.05),(.5,40,.05),(.5,30,.05),(.5,20,.05)]:
    for seed in (101,36117):test(e,f,drift,seed=seed)
for f,drift,off in itertools.product((20.,30.,40.,50.),(0.,.01,.10),(.0,1.5)):
    test(.2,f,drift,off)
for db,br in itertools.product((26.,27.,28.,29.),(100000,145000,180000)):
    for seed in (101,36117):test(.2,40,.05,seed=seed,db=db,br=br)
