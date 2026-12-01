"""Fixed-program sensitivity, integrator convergence, saturation and hardware-loss tests."""
import json
from pathlib import Path
from crt import CRT
from packet import run
HERE=Path(__file__).resolve().parent

if __name__=='__main__':
    base=json.loads((HERE/'calibrated-star.json').read_text())['full 8-way input, design target']
    cases=[('reference',{}),('double time grid',{'samples':768}),('double longitudinal steps',{'slices':12}),('both refinements',{'samples':768,'slices':12}),('no guard fitting',{'fit_guard':False}),
           ('no lap delay jitter',{'delay_jitter_fs':0}),('5 fs delay jitter',{'delay_jitter_fs':5}),('12 fs delay jitter',{'delay_jitter_fs':12}),('25 fs delay jitter',{'delay_jitter_fs':25}),
           ('4 ps edges',{'edge_ps':4}),('10 ps edges',{'edge_ps':10}),('33 ps edges',{'edge_ps':33}),('30 dB isolation',{'isolation_db':30}),('20 dB isolation',{'isolation_db':20}),
           ('3 dB pump loop',{'pump_lap_db':3,'u_ret':.65}),('6 dB pump loop',{'pump_lap_db':6,'u_ret':.48}),('5 dB amp noise figure',{'nsp':1.58}),
           ('measured coupon dispersion',{'walk_ps':.133,'idler_walk_ps':-2.08,'ridge':.025,'slices':18}),('medium aperture',{'walk_ps':.30,'idler_walk_ps':.10,'slices':12}),
           ('ideal group matching',{'walk_ps':0,'idler_walk_ps':0}),('high signal and pump port loss',{'port_db':3.9,'lap_db':1.3,'pump_lap_db':6,'u_ret':.48})]
    with (HERE/'tolerances.jsonl').open('w',buffering=1) as f:
        for seed in [106339,651713]:
            for name,changes in cases:
                c=dict(base);c.update(changes);c.update(seed=seed,calls=9,streams=2);r=run(c,CRT)
                f.write(json.dumps(dict(label=name,seed=seed,changes=changes,result=r),separators=(',',':'),allow_nan=False)+'\n')
