"""Fixed-deck counterpropagating bank packing, W-independent fixture stress."""
from pathlib import Path
import argparse,datetime,json,warnings
import numpy as np
from stationary_run import setup,cases
from banked_star import replay
from duplex import area,timed_setup
HERE=Path(__file__).resolve().parent
def run():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--cases',nargs='+',required=True);p.add_argument('--calls',type=int,default=12);p.add_argument('--reads',type=int,default=96)
    p.add_argument('--seeds',nargs='+',type=int,default=[221813]);p.add_argument('--reflections',nargs='+',type=float,default=[56.,46.,36.]);p.add_argument('--profile',default='locked')
    p.add_argument('--fixture',default='independent-gates');p.add_argument('--clocks',nargs='+',type=float,default=[120.,140.,160.,180.,200.,220.,240.,280.,320.]);p.add_argument('--gate',type=float,default=1.9);p.add_argument('--extra-through-db',type=float,default=.035);p.add_argument('--overrides',default='{}')
    a=p.parse_args();f=HERE/(a.name+'.jsonl');done={tuple(s['index']) for l in f.open() for s in [json.loads(l)]} if f.exists() else set()
    for seed in a.seeds:
      for db in a.reflections:
       for dim in cases(a.cases):
        k=(seed,','.join(map(str,dim)),db,a.fixture,a.extra_through_db,a.reads,a.calls)
        if k in done:continue
        r=dict(index=k)
        try:
            ordinary=a.fixture in ('independent-gates','reciprocal-shared-gate')
            if ordinary:c,gg=setup(*dim,a.profile,opts=json.loads(a.overrides));gg=area(gg,a.fixture,c.get('retime_extracted_guides',False))
            else:c,gg=timed_setup(dim,a.profile,json.loads(a.overrides),a.fixture,a.clocks,a.gate)
            c.update(counterpropagating=True,contra_reflection_db=db,reads=a.reads,
                contra_pump_reflection_db=max(20.,db-3.),contra_delay_ps=min(15.,.35*1000/c['pitch']),device_seed=147841+seed%8131)
            extra=a.extra_through_db if a.fixture in ('independent-gates','staggered-two-gates') else 0.
            for nm in ('lap_db','idler_db','last_signal_return_db','last_idler_return_db'):c[nm]+=extra
            r['geometry']=gg
            with warnings.catch_warnings(),np.errstate(over='raise',invalid='raise'):
                warnings.simplefilter('ignore',RuntimeWarning);v=replay(c,seed,a.calls,1)
            v['logical_direction_paths']=v['guide_sites'];v['physical_waveguides']=gg['physical_guides'];v['physical_simultaneous_port_MAC_per_traversal']=gg['MAC_per_guide_transit']
            json.dumps(v,allow_nan=False);r['result']=v
        except (ValueError,ArithmeticError) as e:r['rejected']=str(e)
        r['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        with f.open('a') as fp:fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
        print(k,[(round(q['full_rms'],3),round(q['reused_core_fj'],3)) for q in r['result']['layers']] if 'result' in r else r['rejected'],flush=True)
if __name__=='__main__':run()
