"""Match material apertures to every occupied guide-local signal/idler pair in the native bus."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
from functools import lru_cache
import json
from pathlib import Path
import random
import sys
import numpy as np
from aperture import HERE, Coupon, walks, cold, strength, pump_profile
sys.path.insert(0,str(HERE.parent/'intermodal'))
from search import ModalCoupon, build, parasite_bound, exact_native

REGIMES={
    'type-II-projected':('cross',.5,1.,.12,.2,.0,1.),
    'type-II-measured-loss':('cross',20.,26.,.35,.55,.0,1.),
    'TE01-optimistic':('modal',.5,1.,.12,.18,.10,.65),
    'TE01-moderate':('modal',1.,2.,.30,.45,.35,.35),
    'TE01-mux-stress':('modal',1.,2.,.30,.45,.8,.35),
}

@lru_cache(maxsize=40)
def support(name):
    with np.load(HERE.parent/'fabric'/('material-support-'+name+'.npz')) as data:
        fs=data['input_detuning_THz'].copy();fi=data['idler_detuning_THz'].copy()
        # native_qpm records [site,input,idler]. Work in [idler,input] order.
        p=data['pair_power_by_site'].astype(float).sum(axis=0).T
        p=p/p.sum();q=float((fs[1]-fs[0])*1000)
        return fs,fi,p,q

def score(d,entry,coarse=True):
    fs,fi,weight,pitch=support(entry['suffix'])
    indices=np.unique(np.round(np.linspace(0,len(fs)-1,min(21,len(fs)))).astype(int)) if coarse else np.arange(len(fs))
    a=fs[indices][None,:];b=fi[indices][:,None]
    w=weight[np.ix_(indices,indices)];w=w/w.sum()
    tp,ti=walks(d);z=(tp*a+(tp-ti)*b)/d.segments
    prof=pump_profile(d)
    H=np.sinc(z)*np.sum(prof*np.exp(1j*(2*np.pi*z[...,None]*d.reset_fraction_error+d.reset_phase_rad)*np.arange(d.segments)),axis=-1)/d.segments
    inv=1/np.maximum(abs(H)**2,1e-14);worst=float(abs(H).min())
    net_loss=d.length_mm/10*d.native_db_cm+(d.segments-1)*d.reset_native_db+getattr(d,'native_mux_db',0.)
    slope0=strength(d,pitch)
    return dict(center_lossless_slope_per_pj=slope0,weakest_field=worst,
                uniform_dense_aperture_slope=slope0/np.mean(inv),
                weighted_aperture_slope=slope0/np.sum(w*inv),
                weighted_after_all_native_visits_slope=slope0/np.sum(w*inv)*10**(-net_loss*entry['visits']/10),
                cumulative_native_loss_db=net_loss*entry['visits'],guide_native_loss_db=net_loss,
                weighted_below_minus20dB_fraction=float(w[abs(H)<.1].sum()),pump_guide_loss_db=cold(d)[1])

def main():
    entries=json.loads((HERE.parent/'fabric/native-material-support.json').read_text())
    geoms=[json.loads(x) for x in (HERE.parent/'intermodal/geometries.jsonl').open()]
    results={};rng=random.Random(713891)
    for entry in entries:
        name=entry['suffix'];fs,_,_,pitch=support(name)
        for key,(material,nat,high,link_n,link_h,mux,delivery) in REGIMES.items():
            pool=[]
            def add(d,idx=None,flip=False):
                z=score(d,entry)
                r=z['weighted_after_all_native_visits_slope']
                if not np.isfinite(r):return
                if len(pool)<6 or r>pool[-1][0]:
                    pool.append((r,idx,flip,d))
                    pool.sort(key=lambda x:-x[0]);del pool[6:]
            for L in (.75,1.25,1.75,2.5,3.5,4.5,6.,8.,10.,12.):
                for j in (1,2,3,4):
                    if material=='cross':
                        add(Coupon(L,j,nat,high,link_n,link_h,reset_fraction_error=.02 if j>1 else 0.))
                    else:
                        for _ in range(32):
                            g=rng.randrange(len(geoms));flip=rng.choice([True,False])
                            d=build(geoms[g],L,j,delivery,nat,high,link_n,reverse=flip)
                            add(replace(d,native_mux_db=mux,reset_high_db=link_h,reset_fraction_error=.02 if j>1 else 0.),g,flip)
            done=[]
            for _,idx,flip,d in pool:
                z=score(d,entry,False);extra={}
                if idx is not None:
                    geom=geoms[idx];ex=exact_native(geom,d.length_mm/d.segments,len(fs),pitch,flip)
                    tp,ti=walks(d);lin=np.sinc((tp*fs[None,:]+(tp-ti)*fs[:,None])/d.segments)
                    extra=dict(exact_vs_linear_max_amplitude=float(abs(ex-lin).max()),
                               unwanted_SH_field_upper=parasite_bound(geom,d.length_mm/d.segments,fs[-1]-fs[0]))
                done.append(dict(coupon=asdict(d),geometry_index=idx,reverse=flip,**z,**extra))
            # Sort only after exact frequency support, vetoing poorly described modes for loaded replay.
            done.sort(key=lambda r:(r.get('unwanted_SH_field_upper',0.)>.10 or r.get('exact_vs_linear_max_amplitude',0.)>.18,
                                    -r['weighted_after_all_native_visits_slope']))
            results[name+'-'+key]=dict(source=entry,material=key,full_grid=len(fs)**2,finalists=done[:2])
        tmp=HERE/'bus-material.tmp';tmp.write_text(json.dumps(results,separators=(',',':'),allow_nan=False))
        tmp.replace(HERE/'bus-material.json')
if __name__=='__main__':main()
