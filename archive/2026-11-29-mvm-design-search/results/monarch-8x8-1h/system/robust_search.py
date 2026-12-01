"""Last semantic refinement: train for gain across loads and account for PSR leakage, finite edges and phase matching."""
import argparse,json,time,datetime as dt
from pathlib import Path
import numpy as np
from crt import CRT
from packet import run

HERE=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--until',required=True);p.add_argument('--physical',action='store_true');p.add_argument('--star',action='store_true');a=p.parse_args()
    base=json.loads((HERE/'frozen.json').read_text())['coarse cooperative relative active fold']
    scenarios={
        'cooperative, aggressive component target': dict(port_db=1.4,lap_db=.15,slope=.032,walk_ps=.15,idler_walk_ps=0.,isolation_db=40,edge_ps=1.5),
        'cooperative, intermediate losses':dict(port_db=2.5,lap_db=.25,slope=.032,walk_ps=.15,idler_walk_ps=0.,isolation_db=40,edge_ps=1.5),
        'cooperative, literature loss proxies':dict(port_db=4.2,lap_db=.6,slope=.032,walk_ps=.15,idler_walk_ps=0.,isolation_db=30,edge_ps=1.5),
        'cooperative, type-II dispersion proxy':dict(port_db=2.5,lap_db=.25,slope=.032,walk_ps=.133,idler_walk_ps=-2.08,isolation_db=40,edge_ps=1.5),
        'cooperative, lower optical conversion':dict(port_db=1.4,lap_db=.15,slope=.008,walk_ps=.15,idler_walk_ps=0.,isolation_db=40,edge_ps=1.5),
        'cooperative, 6 dB pump loop':dict(port_db=1.4,lap_db=.15,slope=.032,walk_ps=.15,idler_walk_ps=0.,isolation_db=40,edge_ps=1.5,pump_lap_db=6.,u_ret=.48),
        'cooperative, direct fresh load':dict(port_db=1.4,lap_db=.15,slope=.032,walk_ps=.15,idler_walk_ps=0.,isolation_db=40,edge_ps=1.5,reads=1),
        'strict CRT at 25 GHz':dict(coarse_output=False,port_db=1.4,lap_db=.15,slope=.032,walk_ps=.15,idler_walk_ps=0.,isolation_db=40,edge_ps=1.5,wrap_output='active',extra_pump_bins=None,samples=360,edge_comp=0.),
        'strict CRT at 50 GHz':dict(coarse_output=False,port_db=1.4,lap_db=.15,slope=.032,walk_ps=.15,idler_walk_ps=0.,isolation_db=40,edge_ps=1.5,wrap_output='active',extra_pump_bins=None,samples=360,edge_comp=0.,spacing_ghz=50),
    }
    if a.star:
        scenarios={
          'star, aggressive component target':dict(port_db=1.4,lap_db=.15,slope=.032,walk_ps=.15,idler_walk_ps=0.,isolation_db=40),
          'star, intermediate component target':dict(port_db=2.5,lap_db=.3,slope=.032,walk_ps=.15,idler_walk_ps=0.,isolation_db=40),
          'star, literature loss proxies':dict(port_db=3.2,lap_db=.6,slope=.032,walk_ps=.15,idler_walk_ps=0.,isolation_db=30),
          'star, six dB pump return':dict(port_db=1.4,lap_db=.15,slope=.032,walk_ps=.15,idler_walk_ps=0.,isolation_db=40,pump_lap_db=6.,u_ret=.48),
          'star, direct fresh load':dict(port_db=1.4,lap_db=.15,slope=.032,walk_ps=.15,idler_walk_ps=0.,isolation_db=40,reads=1),
          'star, reference slope':dict(port_db=1.4,lap_db=.15,slope=.008,walk_ps=.15,idler_walk_ps=0.,isolation_db=40),
          'star, 50 GHz spacing':dict(port_db=1.4,lap_db=.15,slope=.032,walk_ps=.15,idler_walk_ps=0.,isolation_db=40,spacing_ghz=50),
          'star, type-II coupon dispersion':dict(port_db=2.5,lap_db=.3,slope=.032,walk_ps=.133,idler_walk_ps=-2.08,isolation_db=40)
        }
        for c in scenarios.values():c.update(star_output=True,ingress_delays=True,wrap_output='active',edge_comp=0.,extra_pump_bins=64,edge_ps=1.5,star_qpm='common')
    if not a.physical:
        # Fast run applies measured/fixed imperfections except finite walk-off.
        for c in scenarios.values():c.update(walk_ps=0.,idler_walk_ps=0.)
        scenarios.pop('cooperative, type-II dispersion proxy',None);scenarios.pop('star, type-II coupon dispersion',None)
    rng=np.random.default_rng(621721 if a.physical else 822759);elites={k:[] for k in scenarios};j=0
    name='phase-refinement' if a.physical else 'gain-refinement'
    if a.star:name='star-'+name
    with (HERE/(name+'.jsonl')).open('w',buffering=1) as f:
        while time.time()<dt.datetime.fromisoformat(a.until).timestamp():
            key=list(scenarios)[j%len(scenarios)];j+=1;sc=scenarios[key]
            axes={'gain_db':[25,26,26.5,27,27.5,28,28.5,29], 'trim_db':[.5,.75,1.,1.25,1.5], 'terminal_pad':[1,2,4,6], 'ridge':[.001,.006,.015,.035], 'extra_pump_bins':[8,16,24,32,64]}
            extras={k:vs[int(rng.integers(len(vs)))] for k,vs in axes.items()}
            if elites[key] and rng.random()<.65:
                prev=elites[key][rng.integers(len(elites[key]))][1]
                for k in extras:
                    if rng.random()<.78:extras[k]=prev.get(k,extras[k])
            c=dict(base,**extras);c.update(sc);c.update(seed=int(rng.integers(1,2**31)),vacuum=True,calls=5 if a.physical else 10,streams=2,distributed=a.physical,slices=4,steps=3,outer_bins=3.,issue_ns=1.1 if 'strict' in key else .9)
            r=run(c,CRT)
            # Larger independent validation panels sample dips below the six-vector minimum.
            score=r['fj_per_mac']+260*max(0,r['rms']-.103)+13*max(0,.16-r['clean_min_gain_db'])
            elites[key].append((score,c));elites[key].sort(key=lambda x:x[0]);del elites[key][6:]
            f.write(json.dumps(dict(panel=key,utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),config=c,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
