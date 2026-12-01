"""Verify a disabled native-gain cell against the original measured low-route dense cascade."""
import json
from math import isclose
from pathlib import Path
from run_search import BASE,ROUTES,entry

HERE=Path(__file__).resolve().parent


def verify():
    baseline=json.loads(BASE.read_text())
    cfg=dict(baseline,calls=4,seed=743119,guide_slices=6)
    entry('passive-identity',dict(optical=cfg,route=ROUTES[0],soa={}))
    original=json.loads((HERE.parent/'run/raw/00138-semantic.json').read_text())
    current=json.loads((HERE/'records/passive-identity.json').read_text())
    diffs=[]
    for old,new in zip(original['stages'],current['stages']):
        for k in ('whole_record_rms','min_local_gain_db','weight_pj','gate_pj','fj_mac'):
            if not isclose(old[k],new[k],rel_tol=3e-10,abs_tol=5e-12):
                raise AssertionError((k,old[k],new[k]))
            diffs.append(abs(old[k]-new[k]))
    print('Maximum absolute difference across both stages and five output metrics',max(diffs))


if __name__=='__main__':verify()
