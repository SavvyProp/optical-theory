"""Broad, then adaptive and adversarial price/precision screen of the local bank."""
import argparse,json
from collections import defaultdict
from loaded import HERE,evaluate

def panels():
    for geom in ((8,8,8,.5),(8,8,4,2.34),(16,4,8,4.18),(16,8,8,4.18),(9,8,8,1.),(11,8,8,2.)):
        a,n,m,width=geom
        for slope in (.008,.032):
            for db in (22,25.,27.,29.,29.7):
                for br in (30000,60000,110000,180000):
                    for periods in (1,2,3,4):
                        yield dict(n=n,m=m,a=a,width=width,slope=slope,db=db,bright=br,
                             periods=periods,shape='hann' if a>=16 else 'sine',
                             ns=256,steps=3,calls=8)

def switch():
    for p in (1,2,3,4,6):
        for filt in (True,False):
            for comb in (0.,.2,.32,.43):
                for mode in ('high-dfg','sfg','low-dfg'):
                    for kind in ('random','orthogonal','aligned','null','identity','block'):
                        yield dict(kind=kind,high_load='ordinary' if kind not in ('aligned','null') else 'ones',
                            mode=mode,ns=256,steps=3,calls=12,periods=p,comb_width=comb,filter_input=filt)

def refine(path):
    rows=[json.loads(z) for z in (HERE/path).read_text().splitlines()]
    groups=defaultdict(list)
    for r in rows:
        groups[(r['input_stride'],r['rows'],r['cols'],r['slope_per_pj'])].append(r)
    for group,rs in groups.items():
        for cap in (.075,.10,.125):
            ok=[r for r in rs if r['expected_full_packet_rms']<=cap and r['projected_gain_db']>=-.35]
            if not ok:continue
            best=min(ok,key=lambda r:r['total_reused_fj_local_mac'])
            for seed in (7367,9103):
                for kind,load in (('random','ordinary'),('random','complex'),('orthogonal','ordinary'),('aligned','ones'),('null','ones'),('identity','peak'),('random','weak')):
                    r=dict(seed=seed,mode=best['mode'],kind=kind,high_load=load,n=best['cols'],m=best['rows'],a=best['input_stride'],
                       width=best['filter_half_bins'],slope=best['slope_per_pj'],db=best['nom_db'],bright=best['bright'],
                       periods=best['periods'],shape=best['shape'],ns=384,steps=6,calls=96,phase_jitter=.01)
                    yield r

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('panel',choices=('base','filter','refine'));args=ap.parse_args()
    rows=panels() if args.panel=='base' else switch() if args.panel=='filter' else refine('base.jsonl')
    with (HERE/(args.panel+'.jsonl')).open('w') as dst:
        for i,p in enumerate(rows):
            r=evaluate(**p)
            dst.write(json.dumps(r)+'\n')
            if i%12==0:dst.flush()
