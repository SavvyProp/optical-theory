"""Joint nonlinear-coupon optimization for native stationary rings and visit counts.

Sweep the complete independent input/idler native square. A fine tooth must
carry every row-normalized signed matrix coefficient. Score by the *uniform*
harmonic mean of conversion across the grid after every required native pass.
All 3,651 available scalar modal geometries enter the first length/shape
search. Verify finalists on the full grid and screen parasitic even-pump SHG.
"""
import json,math,sys
from pathlib import Path
from dataclasses import replace,asdict
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'material'))
from bus_material import strength,walks,cold,pump_profile,build,exact_native,parasite_bound,Coupon
from stationary_returns import SHAPES
RG={
 'TE01-optimistic':(.5,1.,.12,.18,.65),'TE01-moderate':(1.,2.,.30,.45,.35),
 'type-II-projected':(.5,1.,.12,.20,1.),'type-II-measured-loss':(20.,26.,.35,.55,1.)}
def geom_arrays():
    return [np.array([r[k] for r in SHAPES]) for k in ['ng_high','ng_signal','ng_idler','eta_sfg_lossless_Wcm2']]
def calc(F,pitch,V,key,mode,base):
    ndb,hdb,rn,rh,eff=RG[key];modal=key.startswith('TE01');half=(F-1)*pitch/2000
    bands=np.linspace(-half,half,9);p,s,i,eta=base
    if not modal:p=np.ones(1);s=i=p;eta=np.ones(1)
    limit=abs(eta*eff);pool=[];lens=(.5,.75,1.,1.25,1.5,1.75,2.,2.5,3.,3.5,4.25,5.,6.,7.5,9.,11.)
    for flip in ([True,False] if modal else [False]):
        ss,ii=(i,s) if flip else (s,i)
        for L in lens:
            for J in ([1] if mode=='optimized-one' else [1,2,3,4]):
                if modal:
                    # walks() uses phase mismatch at f_s plus f_i relative to
                    # the external native band center.
                    tp=(p-ss)*L/.299792458;ti=(ii-ss)*L/.299792458
                    per=build(SHAPES[0],L,J,eff,ndb,hdb,rn)
                else:
                    per=Coupon(L,J,ndb,hdb,rn,rh,reset_fraction_error=.02 if J>1 else 0.);a,b=walks(per);tp=np.array([a]);ti=np.array([b])
                zz=(tp[:,None,None]*bands[None,None,:]+(tp-ti)[:,None,None]*bands[None,:,None])/J
                profile=pump_profile(replace(per,reset_high_db=rh));amp=np.sinc(zz)*np.mean(profile)
                # Near-zero center grating sidelobes are not safe to invert for
                # an arbitrary full matrix even if the coarse samples miss them.
                aperture=(abs(tp)+abs(tp-ti))*half/J
                score=np.where(aperture<.96,1/np.mean(1/np.maximum(1e-12,amp**2),axis=(1,2)),0.)
                if modal:score*=eta*eff*L*L
                else:score*=strength(per,pitch)
                score*=10**(-(L/10*ndb+(J-1)*rn)*V/10)
                k=min(20,len(score));idx=np.argpartition(score,-k)[-k:]
                for ix in idx:
                    if score[ix]>0:pool.append((float(score[ix]),int(ix),flip,L,J))
    # Exact geometry checks are cached within repeated active cross sections.
    ordered=sorted(pool,reverse=True);out=[];full=np.linspace(-half,half,F);seen=set()
    for _,idx,flip,L,J in ordered:
        if (idx,flip,L,J) in seen:continue
        seen.add((idx,flip,L,J))
        if modal:
            geom=SHAPES[idx];pp=parasite_bound(geom,L/J,2*half)
            if pp>.10:continue
            d=replace(build(geom,L,J,eff,ndb,hdb,rn,reverse=flip),native_mux_db=0.,reset_high_db=rh,reset_fraction_error=.02 if J>1 else 0.)
        else:d=Coupon(L,J,ndb,hdb,rn,rh,reset_fraction_error=.02 if J>1 else 0.);pp=0.
        tp,ti=walks(d);zz=(tp*full[None,:]+(tp-ti)*full[:,None])/J
        prof=pump_profile(d);H=np.sinc(zz)*np.mean(prof*np.exp(1j*(2*np.pi*zz[...,None]*d.reset_fraction_error)*np.arange(J)),axis=-1)
        emax=0.
        if modal:
            ex=exact_native(geom,L/J,F,pitch,flip);emax=float(abs(ex-np.sinc(zz)).max())
            if emax>.18:continue
        gross=strength(d,pitch)/np.mean(1/np.maximum(1e-14,abs(H)**2));native=cold(d)[0]
        out.append(dict(coupon=asdict(d),geometry_index=idx if modal else None,reverse=flip,weakest_field=float(abs(H).min()),
            raw_uniform_slope_per_pJ=float(gross),net_after_native_visits_slope_per_pJ=float(gross*10**(-native*V/10)),
            native_guide_db_per_visit=native,exact_vs_linear_max_amplitude=emax,unwanted_SH_field_upper=pp))
        if len(out)>=5:break
    return sorted(out,key=lambda z:-z['net_after_native_visits_slope_per_pJ'])
def main():
    path=HERE/'stationary-material-cards.json';cards=json.load(path.open()) if path.exists() else {};base=geom_arrays()
    dims=[(64,25.,16),(64,25.,32),(64,25.,64),(32,25.,32),(32,25.,16),(128,25.,32),(128,25.,16),(128,25.,64),(96,25.,32),(180,18.,30),(256,12.5,32),(128,25.,128)]
    for F,p,V in dims:
        for key in RG:
            for mode in ['optimized-one','optimized-reset']:
                k=f'{F}-{p:g}-{V}-{key}-{mode}'
                if k in cards:continue
                cards[k]=calc(F,p,V,key,mode,base)
                tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(cards,separators=(',',':'))+'\n');tmp.replace(path)
                print(k,len(cards[k]),flush=True)
if __name__=='__main__':main()
