"""Preregistered, independently seeded comparison of common-pitch native registers."""
from dataclasses import asdict,replace
from pathlib import Path
import argparse,json,math,time
from ring import Config,replay
from weak import HERE,END

def reference(m,k,p,loss='low',route='block',nsp=1.6,reads=96,**kw):
    port,lap,exchange={'low':(1.4,.15,.20),'medium':(2.5,.30,.35),'high':(3.9,.60,.60),'ambitious':(.8,.08,.10)}[loss]
    return replace(Config(modes=m,teeth=k,parallel=p,route=route,reads=reads,port_db=port,
               lap_db=lap,idler_lap_db=lap,exchange_db=exchange,nsp=nsp,gain_db=26.4,
               trim_db=.37,bright=180000,slope=.032,u_ret=.868,pump_lap_db=1.08,
               gate_mm=1.9,slot_ps=140.,pitch_mm=.035,isolation_db=46.,lap_jitter=.006,
               guard_fit=1.,terminal_fit=1.,terminal_pad=3.,terminal_roll=2.,
               filter_reg=.1,spill_reg=.1,edge_ps=1.5,code='quadratic',
               walk_ps=.15,idler_walk_ps=0.,slices=3,steps=3,samples_per_tooth=6),**kw)
def seeds():
    yield 'hold64',reference(2,32,4)
    yield 'hold128',reference(2,64,4)
    yield 'hold256',reference(4,64,8,gain_db=25.7,trim_db=.45)
    yield 'hold128-four',reference(4,32,4)
    yield 'hold64-legacy',reference(1,64,4)
    yield 'hold128-legacy',reference(1,128,8)
    yield 'hold256-two',reference(2,128,8,trim_db=.65)
    yield 'hold512',reference(8,64,8,gain_db=25.15,trim_db=.62)
    yield 'hold256-four-visit64',reference(4,64,4,gain_db=25.5,trim_db=.55)
    yield 'hold128-travel',reference(2,64,4,route='travel')
    yield 'hold128-serial',reference(2,64,4,soa_group=2,tdm_gap_ps=160.)
def run(rows,path,calls,streams,seed,kinds=('dense',)):
    rows=list(rows)
    old=set()
    if path.exists():
        for l in path.open():
            if l.endswith('\n'):
                r=json.loads(l);old.add((r['name'],r['seed'],r['kind']))
    with path.open('a',buffering=1) as fp:
        for key,c in rows:
            for kind in kinds:
                if time.time()>=END:return
                if (key,seed,kind) in old:continue
                begin=time.time()
                try:r=replay(c,seed,calls,streams,kind)
                except (ValueError,ArithmeticError) as exc:r=dict(config=asdict(c),seed=seed,kind=kind,failed=str(exc))
                r.update(name=key,seconds=time.time()-begin)
                fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
                print(key,kind,round(r['seconds'],1),[(round(x['fj_mac'],3),round(x['full_rms'],3),round(x['min_local_gain_db'],3)) for x in r.get('stages',[])],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='fixed-96');p.add_argument('--seed',type=int,default=601379);p.add_argument('--calls',type=int,default=96);p.add_argument('--streams',type=int,default=2);p.add_argument('--names',default='');p.add_argument('--kinds',default='dense');a=p.parse_args()
    wanted=set(a.names.split(','));rows=[(n,c) for n,c in seeds() if not a.names or n in wanted]
    run(rows,HERE/(a.out+'.jsonl'),a.calls,a.streams,a.seed,a.kinds.split(','))
