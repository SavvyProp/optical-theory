"""Frequency-staggered native WDM ports and one cyclic physical AWGR.

An arbitrary matrix is programmed using a sum of two-beam DFG interactions.
One nonlinear site is tied to each output mode. Its idler register accumulates
all source groups. A terminal coarse band selects its mode's contiguous K teeth.
"""
from functools import lru_cache
from math import gcd, ceil, sqrt, log10
import numpy as np


@lru_cache(maxsize=128)
def chart(m, k, stride, guard=0):
    if not (1 <= m and k >= m and k % m == 0 and gcd(m, stride) == 1):
        raise ValueError("The chart requires k divisible by m and bijective input wiring")
    # Relative to one output mode. Source groups differ only by center offset g.
    source = np.array([p*stride+j for p in range(m) for j in range(0,k,m)])
    if len(set(source)) != k:
        raise AssertionError("Native coordinates collide after the physical AWGR")
    rows = np.arange(k)
    # Store useful weights only at pump addresses that drive a desired output.
    pumps = np.unique((source[:,None]+rows).ravel())
    classes = []
    for pump in pumps:
        relative = pump-source
        support = (relative >= -guard) & (relative < k+guard)
        where = np.flatnonzero(support)
        classes.append((int(pump), where, relative[where]))
    return source, pumps, tuple(classes)


@lru_cache(maxsize=1024)
def conditioned(m,k,s,guard,repeats,phase_den):
    source,pumps,classes=chart(m,k,s,guard)
    min_repeats=max(len(ix) for _,ix,_ in classes)
    if repeats<min_repeats:
        return None
    # CW field transfer from the bank of delayed signal copies. An equal phase
    # on every coefficient of a single row is calibrated directly into its pump.
    ph=np.exp(2j*np.pi*np.arange(repeats)[None,:]*(source%phase_den)[:,None]/phase_den)
    norm_squared=0.; cond=1.; cache={}
    for _, src, outs in classes:
        key=tuple(src)
        if key not in cache:
            h=ph[src]
            eig=np.linalg.eigvalsh(h@h.conj().T)
            if eig[0]<max(1e-10,1e-9*eig[-1]):
                return None
            cache[key]=(np.linalg.pinv(h),float(np.sqrt(eig[-1]/eig[0])))
        inverse,temp=cache[key]
        active=(outs>=0)&(outs<k)
        norm_squared+=np.linalg.norm(inverse[:,active])**2
        cond=max(cond,temp)
    return float(norm_squared/k**2),cond,min_repeats


def field_program(w, m, k, s, guard, repeats, den):
    source,pumps,classes=chart(m,k,s,guard)
    phase=np.exp(2j*np.pi*source[:,None]*np.arange(repeats)[None,:]/den)
    indep={}
    mask=np.zeros((repeats,len(pumps)),dtype=complex)
    for i,(_,ii,oo) in enumerate(classes):
        key=tuple(ii)
        if key not in indep:
            indep[key]=np.linalg.pinv(phase[ii])
        wants=np.zeros(len(ii));take=(oo>=0)&(oo<k)
        wants[take]=w[oo[take],ii[take]]
        mask[:,i]=indep[key]@wants
    return pumps,mask


def screen(c):
    m,k,s=c['m'],c['k'],c['stride'];n=m*k
    source,pumps,groups=chart(m,k,s,c['guard'])
    dmin=max(len(a) for _,a,_ in groups)
    d=dmin+c['extra']
    cond=conditioned(m,k,s,c['guard'],d,c['den'])
    if cond is None: return None
    b,cnd,_=cond
    grid=np.unique((np.arange(m)[:,None]*s+np.arange(k)).ravel())
    pu=np.unique((grid[:,None]+grid).ravel())
    span=(pu[-1]-pu[0])*c['pitch']/1000
    if len(pu)>c['cap'] or span>6.5+1e-9:return None
    hpj=1.28991e-7
    gain=10**(c['gain']/10); readers=c['reads']; ret=10**(-c['pump_db']/20); coupling=.85
    refill=1 if readers==1 else (1+(readers-1)*(1-coupling*ret)**2)/(readers*(1-coupling**2))
    tvis=m*d
    # Equal signal and idler per-lap loss; total path crosses tvis-1 lossy laps.
    path_db=c['awgr_db']+c['ports_db']+c['lap_db']*(tvis-1)+c['wrap_db']
    exposure=c['periods']*25/c['pitch']
    pump=n*b*10**(path_db/10)*exposure/(gain*.25*c['slope'])*refill
    soa=hpj*n*((1-1/gain)*c['brightness']+(gain-1)*c['periods'])/.121
    noise=sqrt((gain-1)*c['periods']/c['brightness'])
    period=1000/c['pitch']
    lap=max(160.,c['periods']*period + (m-1)*period/m+12.)
    issue=(tvis+1)*lap+period
    tops=2*n*n/issue       # 2 real operations/MAC and issue in ps.
    return dict(N=n,sites=m,visits_per_guide=tvis,useful_macs_per_transit=n**2/(m*tvis),
                native_max_bin=int(grid[-1]),pump_union=len(pu),pump_per_site=len(pumps),
                global_span_THz=span,phase_visits=d,condition=cnd,normalized_pump_energy=b,
                estimated_pump_pJ=pump,estimated_soa_pJ=soa,
                weak_core_fJ_per_MAC=1000*(pump+soa)/n**2,ase_field_rms_floor=noise,
                unpipelined_clock_ps=issue,unpipelines_top_s=tops,physical_awgr_radix=m,
                physical_awgr_count=int(m>1),filtered_native_output_samples=k)


def random_config(rng):
    m=int(rng.choice([2,3,4,5,6,7,8]))
    k=m*int(rng.choice([1,1,1,2,3,4]))
    strides=[s for s in range(1,2*k+5) if gcd(s,m)==1]
    return dict(m=m,k=k,stride=int(rng.choice(strides)),guard=int(rng.choice([0,0,1,2,4])),
                extra=int(rng.choice([0,0,1,2,4])),den=int(rng.integers(2,2*max(k,m)+10)),
                pitch=float(rng.choice([12.5,25.,50.])),cap=int(rng.choice([64,128,256])),
                gain=float(rng.choice([25.,27.,28.,29.,29.5])),periods=int(rng.choice([1,2,4])),
                brightness=180000.,reads=int(rng.choice([1,96])),slope=float(rng.choice([.008,.032])),
                pump_db=float(rng.choice([1.08,3.,6.])),lap_db=float(rng.choice([.15,.30,.60])),
                awgr_db=float(rng.choice([.8,1.8,3.,5.])),ports_db=.6,wrap_db=float(rng.choice([0.,3.0103])))


def optimize(until):
    import argparse, datetime, gzip, json, os, time
    from pathlib import Path
    here=Path(__file__).resolve().parent
    stop=datetime.datetime.fromisoformat(until).timestamp()
    rng=np.random.default_rng(488163)
    count=kept=0; elite={}; best_all={}; start=time.time()
    outp=here/'chart-search.jsonl.gz'
    # Running gzip member is sync-flushed at each checkpoint. An independent
    # compact snapshot remains readable while ongoing trials are written.
    with gzip.open(outp,'at',compresslevel=3) as out:
        while time.time()<stop:
            c=random_config(rng)
            if elite and rng.random()<.55:
                parent=dict(list(elite.values())[int(rng.integers(len(elite)))][1])
                for key in rng.choice(list(c),size=3,replace=False):
                    if key not in ('m','k','stride'):parent[key]=c[key]
                c=parent
            count+=1
            r=screen(c)
            if r is not None:
                kept+=1
                key=(r['N'],c['cap'],c['reads'],c['slope'],c['wrap_db'],c['awgr_db'])
                score=r['weak_core_fJ_per_MAC']+120*max(0.,r['ase_field_rms_floor']-.10)+.02*r['visits_per_guide']
                if key not in elite or score<elite[key][0]:
                    elite[key]=(score,c,r)
                    out.write(json.dumps(dict(t=time.time(),trial=count,config=c,result=r),separators=(',',':'))+'\n')
            if count==1 or time.time()-start>20:
                status=dict(t=time.time(),trials=count,accepted=kept,retained=len(elite),until=until,
                            representatives=sorted(elite.values(),key=lambda x:x[0])[:12])
                tpath=here/'chart-status.tmp';tpath.write_text(json.dumps(status,indent=1));tpath.replace(here/'chart-status.json')
                out.flush();start=time.time()
    final=dict(trials=count,accepted=kept,retained=len(elite),finished=time.time(),best=list(elite.values()))
    (here/'chart-front.json').write_text(json.dumps(final,indent=1))


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--until',required=True);optimize(ap.parse_args().until)
