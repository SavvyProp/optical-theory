"""Independent brightness and SOA nominal-gain grid at fixed architecture and ports."""
from dataclasses import replace,asdict
import json,time,warnings
from weak import HERE
from decision_a import point
from training import bounded_pilot

def run():
    path=HERE/'low-brightness-grid.jsonl';seen={(r['photons'],r['gain_db']) for r in map(json.loads,path.open())} if path.exists() else set()
    with path.open('a',buffering=1) as out:
        for b in (60000,90000,120000,40000,180000):
            for g in (21.,23.,25.,27.,19.):
                if (b,g) in seen:continue
                c=replace(point(),bright=b,gain_db=g,samples_per_tooth=4,min_samples=48,walk_ps=0.,slices=1,steps=2,fit_samples=6)
                try:
                    with warnings.catch_warnings():warnings.simplefilter('ignore',RuntimeWarning);r=bounded_pilot(c)
                except (ValueError,ArithmeticError,TimeoutError) as exc:r=dict(failed=str(exc),config=asdict(c))
                r.update(photons=b,gain_db=g);out.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    return dict(artifact=path.name)
