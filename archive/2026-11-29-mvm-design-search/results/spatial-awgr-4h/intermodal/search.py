"""Finite-tooth aperture, manufacturable grating pitch and parasitic SH bounds for modal DFG."""
from dataclasses import dataclass,asdict
from datetime import datetime,timezone
from pathlib import Path
import json
import math
import random
import sys
import time
import numpy as np
from guide import HERE, C, L_LOW,L_HIGH,mode
sys.path.insert(0,str(HERE.parent/'material'))
from aperture import Coupon,analyze,walks,C_MM_PS

@dataclass(frozen=True)
class ModalCoupon(Coupon):
    ng_high: float=2.3
    ng_signal: float=2.25
    ng_idler: float=2.25
    native_mux_db: float=0.

def build(row,length,segments,delivery,native,high,reset,reverse=False):
    s,i=row['ng_signal'],row['ng_idler']
    return ModalCoupon(length,segments,native,high,reset,reset*1.5,row['eta_sfg_lossless_Wcm2']*delivery,
                       ng_high=row['ng_high'],ng_signal=i if reverse else s,ng_idler=s if reverse else i)

def parasite_bound(row,length,span_thz):
    ng=[row['ng_signal'],row['ng_idler']]
    worst=0.
    for path in row['parasites']:
        # Source-centered rectangular aperture. Subtract full independent
        # frequency detunings before bounding the sinc side lobes.
        spread=2*np.pi*span_thz/2*(abs(path['ng_high']-ng[path['a']])+abs(path['ng_high']-ng[path['b']]))/C_MM_PS
        period=row.get('grating_wavevector_per_mm',2*np.pi*1000/row['period_um'])
        bare=path['mismatch_per_mm']+period
        top=max(15,2*int(math.ceil((abs(bare)+spread)/abs(period)))+1)
        # Square-wave poling has both signs of each odd spatial harmonic.
        # Bound the omitted tail using |bare - l*K| > |l*K|/2.
        paras=8/(length*abs(period)*top)
        for harmonic in range(-top,top+1,2):
            det=max(0,abs(bare-harmonic*period)-spread)*length/2
            paras+=min(1,1/max(det,1e-10))/abs(harmonic)
        worst=max(worst,abs(path['signed_overlap_ratio'])*paras)
    return worst

def exact_native(row,length,k,pitch,reverse=False):
    # Central native mode grid. An output guide assigned its own shifted band
    # requires a separate calculation at its own carrier for staggered ports.
    j=(np.arange(k)-(k-1)/2)*pitch*.001
    shift=j[:,None]+j[None,:]
    w,h,e=[row[t] for t in ('width_um','height_um','etch_um')]
    c_thz_um=C*1e-6
    def beta(l,s,bins):
        out=[]
        for a in np.ravel(bins):
            lam=c_thz_um/(c_thz_um/l+a)
            sol=mode(float(lam),w,h,e,s)
            if sol is None:raise ValueError('cutoff inside occupied comb')
            out.append(2*np.pi*sol[0][0]/lam*1000)
        return np.array(out).reshape(np.shape(bins))
    a,b=(1,0) if reverse else (0,1)
    high,ii=np.unique(shift.round(9),return_inverse=True)
    center=beta(L_HIGH,1,0.)-beta(L_LOW,a,0.)-beta(L_LOW,b,0.)
    diff=beta(L_HIGH,1,high)[ii].reshape(k,k)-beta(L_LOW,a,j)[None,:]-beta(L_LOW,b,j)[:,None]-center
    return np.sinc(diff*length/(2*np.pi))

def main():
    rows=[json.loads(l) for l in (HERE/'geometries.jsonl').open()]
    meta=json.loads((HERE.parent/'campaign.json').read_text())
    end=datetime.fromisoformat(meta['deadline_utc']).timestamp()
    out=HERE/'frontier.json';status=HERE/'status.json'
    old=json.loads(out.read_text()) if out.exists() else {}
    i=old.get('trials',0);best=old.get('best',{})
    arch=[(2,32,0,16),(2,64,0,32),(4,32,0,16),(8,8,13,8),(10,10,13,10),(8,8,-1,8),(10,10,-1,10)]
    lens=[1.5,2.,3.,4.,5.,6.,7.5,9.,12.]
    regime={'projection':(.65,.5,1.,.12,.1), 'moderate':(.35,1.,2.,.30,.35),
            'demonstrated-mux-proxy':(.35,1.,2.,.30,.8)}
    with (HERE/'accepted.jsonl').open('a',buffering=1) as log:
        while time.time()<end:
            rng=random.Random(304193+i);m,k,stride,visits=rng.choice(arch);pitch=rng.choice([12.5,25.,25.,40.])
            env=rng.choice(list(regime));g=regime[env];key=f'{m}x{k}-stride{stride}-{pitch}-{env}'
            rid=rng.randrange(len(rows));j=rng.choice([1,2,3,4]);length=rng.choice(lens);flip=rng.choice([False,True])
            if key in best and rng.random()<.6:
                par=best[key];idx=par['geometry_index'];rid=min(len(rows)-1,max(0,idx+rng.choice([0,0,-1,1,rng.randrange(-75,76)])))
                if rng.random()<.6:j=par['coupon']['segments']
                if rng.random()<.6:length=max(1.,min(15.,par['coupon']['length_mm']*rng.uniform(.82,1.22)))
                if rng.random()<.7:flip=par['reverse']
            geom=rows[rid];d=build(geom,length,j,*g[:4],reverse=flip)
            r=analyze(d,m,k,stride,pitch,visits)
            # A signal/idler multiplexer pair is traversed at every site.
            # Their combined excess loss gets charged even for accurately phased modes.
            slope=r['equal_dense_effective_slope_per_pj']*10**(-visits*g[4]/10)
            span=((m*k if stride==-1 else (m-1)*stride+k) if stride else k)*pitch/1000
            paras=parasite_bound(geom,length/j,span)
            score=slope/(1+5*max(0.,paras-.015))
            if key not in best or score>best[key]['score']:
                rec=dict(index=i,key=key,geometry_index=rid,geometry=geom,coupon=asdict(d),reverse=flip,
                         pair_mux_db=g[4],score=score,equal_dense_slope_after_mux=slope,
                         parasitic_field_upper=paras,weak=r)
                best[key]=rec;log.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n')
            i+=1
            if i%250==0:
                stamp=datetime.now(timezone.utc).isoformat()
                tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=i,best=best)));tmp.replace(out)
                stmp=status.with_suffix('.tmp');stmp.write_text(json.dumps(dict(trials=i,geometries=len(rows),updated_utc=stamp)));stmp.replace(status)
                time.sleep(.3)
    stamp=datetime.now(timezone.utc).isoformat()
    out.write_text(json.dumps(dict(trials=i,best=best)));status.write_text(json.dumps(dict(trials=i,complete=True,updated_utc=stamp)))
if __name__=='__main__':main()
