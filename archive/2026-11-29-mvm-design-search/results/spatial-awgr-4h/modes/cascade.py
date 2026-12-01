"""Successive distinct physical modules and difficult, bounded signed input cases."""
from dataclasses import asdict,replace
import json,time,warnings
from decision_a import point
from ring import replay
from weak import HERE,END
if __name__=='__main__':
    p=HERE/'cascade-and-stress.jsonl';done=set()
    if p.exists():done={json.loads(l)['name'] for l in p.open() if l.endswith('\n')}
    with p.open('a',buffering=1) as fp:
        c=point()
        for kind in ('dense','orthogonal','identity','permutation','householder','unit-aligned','aligned','operator-normal','unit-rank-one','near-null'):
            for depth in ((2,4,8,16) if kind in ('dense','orthogonal') else (2,)):
                name=f'{kind}-{depth}stages'
                if name in done:continue
                if time.time()>=END:break
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore',RuntimeWarning);r=replay(c,71573,16,2,kind,depth=depth)
                except (ValueError,ArithmeticError) as ex:r=dict(config=asdict(c),failed=str(ex),kind=kind,depth=depth)
                r['name']=name;fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
                print(name,[(round(s['full_rms'],3),round(s['min_local_gain_db'],2)) for s in r.get('stages',[])[-2:]],flush=True)
