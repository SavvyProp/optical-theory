"""Optimize paired type-0 losses via coherent active/bypass taps around both low-mode fields."""
from dataclasses import replace,asdict
import json,math,time,warnings
from bridge import Bridge,effective,solve
from fixed import reference
from weak import HERE,END,weak

def best_t(V,active_db,bypass_db):
    a=10**(-active_db/20);b=10**(-bypass_db/20)
    return min(1.,b/max(1e-12,V*(b-a)))
def picks():
    records=[]
    for n in (64,128,256,512):
        for m in (2,4,8):
            k=n//m
            if not 8<=k<=128:continue
            for p in [2,4,8,16]:
                if p>k or n/p>128:continue
                for L in (2.,3.5,5.,7.):
                    o=Bridge(length_mm=L,grating_sections=6,spatial_slices=6)
                    active=o.low_db_cm*L/10+o.end_to_end_hybrid_db
                    t0=best_t(n//p,active,.03)
                    for ts,ti in ((1.,1.),(t0,t0),(max(.15,.68*t0),max(.15,.68*t0)),(t0,1.),(1.,t0)):
                        # Attach two real couplers at each tapped rail; each
                        # binary coupler has 0.025 dB excess in this screen.
                        ds=.10+(.05 if ts<1 else 0.);di=.10+(.05 if ti<1 else 0.)
                        c=reference(m,k,p,route='travel',common_bus='none',gain_db=28.,trim_db=.1,nsp=1.6,
                                 slot_ps=168.,lap_db=ds,idler_lap_db=di,walk_ps=0.,slices=1,
                                 signal_tap=ts,idler_tap=ti,bypass_db=.03,samples_per_tooth=4,min_samples=48,
                                 model_fit='scalar',fit_samples=8,fit_target_db=.15)
                        d=asdict(effective(c,o));w=weak(d)
                        # Co-polarized weak response against actual q distribution.
                        # Expensive loaded cases are seeded by this loss and
                        # approximate conversion proxy, independently by width.
                        name=f'N{n}-M{m}-P{p}-{L:g}mm-{ts:.3f}-{ti:.3f}'
                        records.append((w['fj_mac'],name,c,o))
    return records
if __name__=='__main__':
    rows=picks();out=HERE/'bridge-tap-pilot.jsonl';seen={}
    if out.exists():seen={json.loads(l)['name'] for l in out.open() if l.endswith('\n')}
    selected=[]
    for n in (64,128,256,512):
        choices=sorted((r for r in rows if r[2].modes*r[2].teeth==n),key=lambda r:r[0])
        by={}
        for a in choices:
            key=a[2].modes,a[2].parallel,round(a[3].length_mm)
            by.setdefault(key,a)
        selected.extend(list(by.values())[:9])
        selected.extend(choices[:4])
    with out.open('a',buffering=1) as fp:
        for score,name,c,o in selected:
            if time.time()>=END:break
            if name in seen:continue
            seen.add(name) if isinstance(seen,set) else seen.update({name:1})
            start=time.time()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore',RuntimeWarning);r=solve(c,o,58673,5,1)
            except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),config=asdict(effective(c,o)),bridge=asdict(o))
            r.update(name=name,weak_fj=score,seconds=time.time()-start);fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
            print(name,[(round(x['fj_mac'],2),round(x['full_rms'],3)) for x in r.get('stages',[])],flush=True)
