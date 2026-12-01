"""Loaded extended-record passive routing checks and thin-pulse energy ledgers."""
import datetime,json
import numpy as np
from passive_inlet import FullInlet
from taper_holdout import BASE
from local_area import local
from tile_packet import HERE,replay


def run(frozen=False):
    path=HERE/('passive-full-holdouts.jsonl' if frozen else 'passive-full-pilot.jsonl');done=set()
    if path.exists():done={(r['case'],r['seed']) for r in map(json.loads,path.open())}
    with path.open('a',buffering=1) as out:
        for seed in ([41952721,74841467] if frozen else [125517]):
            for s in ([9,13,15] if not frozen else [13,15]):
                for t in ([.25,.45,.65] if not frozen else [.45]):
                    for step,e in ([(1,0),(1,1),(2,1)] if not frozen else [(1,0),(1,1)]):
                        for cg in ([8,16] if not frozen and t==.45 and s==13 else [12]):
                            c={**BASE,'stride':s,'wrapper':'direct','pump_bin_step':step,'family':'full-inlet','period_count':2,'native_center_T':t,'cg_steps':cg,'loaded_epochs':e,'cg_extra_bins':4,'pump_cap':516,
                              'pack':2,'gate_mm':1.9,'nsp':1.,'brightness':180000.,'gain':28.5,'deployment_trim_db':.2}
                            nm=f's{s} center{t} step{step} epochs{e} cg{cg}';area=local(c);c['issue_ps']=area['issue_ps']
                            if (nm,seed) in done:continue
                            try:
                                with np.errstate(over='raise',invalid='raise'):r=replay(c,seed,96 if frozen else 8,1,factory=FullInlet)
                                json.dumps(r,allow_nan=False)
                            except (ValueError,ArithmeticError) as exc:r=dict(failed=str(exc),settings=c)
                            out.write(json.dumps(dict(case=nm,layout=area,result=r,seed=seed,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':
    import sys
    run('--frozen' in sys.argv)
