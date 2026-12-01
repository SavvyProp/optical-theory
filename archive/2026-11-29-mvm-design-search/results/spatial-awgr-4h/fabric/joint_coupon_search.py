"""Joint nonlinear guide, passive modal return, and arbitrary dense mask sweep.

The weak objective is mean matrix-program power after solving each pump-sum's
dispersive Vandermonde problem on both native and exterior idlers. Active coupon
thickness, etch depth, orientation, local poling length and passive widths are
searched together, rather than selecting a phase-matched nonlinear guide before
designing its common-mode return. Modeled gain, circuits and full time-domain
holdouts are evaluated separately.
"""
import argparse,datetime,gzip,json,sys,time,math
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'material'))
from bus_material import build,walks,cold,pump_profile,strength,parasite_bound,exact_native
from stationary_returns import SHAPES,dispersion
from return_lp import synthesize_lp
from stationary_cards import RG,geom_arrays

def higher_coeff(ret):
    x=np.asarray(ret['native_detuning_THz']);ph=np.asarray(ret['low_mode_group_phase_samples_rad'])
    out=[]
    for a,G in zip(ph,(ret['signal_gdd_ps2'],ret['idler_gdd_ps2'])):
        R=a-.5*G*(2*np.pi*x)**2;X=np.stack([x**k for k in range(3,7)],axis=1)
        y=np.linalg.lstsq(X,R,rcond=None)[0];out.append([0.,0.,0.,*map(float,y)])
    return out

def weak_cost(F,pitch,V,d,ret,full=False):
    L=F//V;mid=.5*(F-1);f=np.arange(F);allU=np.arange(2*F-1)
    chosen=allU if full else np.unique(np.rint(np.linspace(0,2*F-2,15)).astype(int))
    z=(f-mid)*pitch/1000
    sp,ip=higher_coeff(ret);phi=lambda x,gd,poly:.5*gd*(2*np.pi*x)**2+np.polynomial.polynomial.polyval(x,poly)
    sg=phi(z,ret['signal_gdd_ps2'],sp)
    total=0.;entries=0;peak=0.;cap=0.;tp,ti=walks(d);prof=pump_profile(d);t=np.arange(V)
    for u in chosen:
        rr=u-f;valid=(rr>=0)&(rr<F);fi=(rr-mid)*pitch/1000
        ig=phi(fi,ret['idler_gdd_ps2'],ip);theta=2*np.pi*f/F+sg+ig
        Q=(tp*z+(tp-ti)*fi)/d.segments
        surf=np.sinc(Q)*np.mean(prof*np.exp(2j*np.pi*Q[:,None]*d.reset_fraction_error*np.arange(d.segments)),axis=1)
        for a in range(L):
            ind=np.arange(a,F,L);use=valid[ind]
            if not np.any(use):continue
            A=np.exp(1j*np.outer(theta[ind],t))/np.sqrt(V)
            # Solve all nonzero target components for a uniform dense W. The
            # columns outside the native idler band must still be nulled.
            try:inv=np.linalg.inv(A)
            except np.linalg.LinAlgError:return 1e100,1e100
            norms=np.sum(abs(inv)**2,axis=0)
            price=norms[use]/np.maximum(abs(surf[ind][use])**2,1e-14)
            if np.any(price>1e14):return 1e100,1e100
            total+=price.sum();entries+=len(price);peak=max(peak,float(norms.max()))
    return float(total/max(1,entries)),peak

def run():
    ap=argparse.ArgumentParser();ap.add_argument('--max-segments',type=int,default=3);ap.add_argument('--regimes',nargs='+',default=['TE01-optimistic','TE01-moderate']);ap.add_argument('--support-ratio',type=float,default=1.);ap.add_argument('--name',default='joint-coupon-cards');ap.add_argument('--dims',nargs='+',required=True);ap.add_argument('--seed',type=int,default=525991);ap.add_argument('--budget',type=int,default=130);a=ap.parse_args()
    out=HERE/(a.name+'.json');raw=HERE/(a.name+'.jsonl.gz');prev=json.loads(out.read_text()) if out.exists() else {}
    p,s,i,etas=geom_arrays();rng=np.random.default_rng(a.seed);N=len(SHAPES)
    for dim in a.dims:
        h,L,F,pitch=(float(x) for x in dim.split(','));h,L,F=int(h),int(L),int(F);V=F//L;half=(F-1)*pitch/2000
        for regime in a.regimes:
            nat,high,rn,rh,eff=RG[regime]
            tag=f'{h}-{L}-{F}-{pitch:g}-{regime}'
            if tag in prev:continue
            candidates=[];axes=np.linspace(-half,half,7);total=0
            for flip in (False,True):
                ss,ii=(i,s) if flip else (s,i)
                for length in (.75,1.,1.25,1.5,2.,2.5,3.,3.5,4.5,5.5,7.):
                    for j in range(1,a.max_segments+1):
                        tp=(p-ss)*length/.299792458;ti=(ii-ss)*length/.299792458
                        z=(tp[:,None,None]*axes[None,None,:]+(tp-ti)[:,None,None]*axes[None,:,None])/j
                        cap=half*(abs(tp)+abs(tp-ti))/j
                        cost=np.mean(1/np.maximum(np.sinc(z)**2,1e-15),axis=(1,2));rawscore=etas*eff*length**2/cost*10**(-(length*.1*nat+(j-1)*rn)*V/10)
                        rawscore[cap>=.95]=0.
                        # Keep multiple process thicknesses and etch depths;
                        # their available passive dispersion differs materially.
                        for hi in range(0,N,38):
                            tail=rawscore[hi:hi+38]
                            if not len(tail):continue
                            lo=int(np.argmax(tail));idx=hi+lo
                            if tail[lo]>0:candidates.append((float(tail[lo]),idx,flip,length,j))
            candidates.sort(reverse=True);unique=[];seen=set()
            for item in candidates:
                score,idx,flip,mm,j=item;shape=SHAPES[idx]
                group=(shape['height_um'],shape['etch_um'],flip,round(mm,1),j)
                if group in seen:continue
                seen.add(group);unique.append(item)
            # Deterministic top and thickness-diverse randomized exploration.
            sample=unique[:a.budget//2]
            top=unique[:min(len(unique),12*a.budget)]
            if top:
                ww=np.array([x[0] for x in top]);ww/=ww.sum()
                sample+= [top[k] for k in rng.choice(len(top),min(a.budget,len(top)),replace=False,p=ww)]
            front=[]
            for rawscore,idx,flip,mm,j in sample:
                if parasite_bound(SHAPES[idx],mm/j,2*half)>.1:continue
                d=replace(build(SHAPES[idx],mm,j,eff,nat,high,rn,reverse=flip),native_mux_db=0.,reset_high_db=rh,reset_fraction_error=.02 if j>1 else 0.)
                for clock in ([160.,200.] if pitch>=18 else [240.,280.]):
                    for multi in [False,True]:
                        ret=synthesize_lp(idx,flip,mm,j,F,pitch,clock,1.9,multi,support_ratio=a.support_ratio)
                        if not ret or ret['minimum_length_among_active_segments_mm']<.08:continue
                        penalty,largest=weak_cost(F,pitch,V,d,ret)
                        score=strength(d,pitch)*10**(-cold(d)[0]*V/10)/penalty
                        v=dict(h=h,L=L,F=F,pitch=pitch,clock=clock,regime=regime,geometry_index=idx,reverse=flip,coupon=asdict(d),
                            passive_return=ret,second_etch_allowed=multi,score=float(score),mean_mask_power_cost=float(penalty),worst_inverse_column_power=largest)
                        total+=1
                        with gzip.open(raw,'at',compresslevel=2) as fp:fp.write(json.dumps({k:v[k] for k in ('h','L','F','clock','regime','geometry_index','reverse','second_etch_allowed','score','mean_mask_power_cost','worst_inverse_column_power')},separators=(',',':'))+'\n')
                        if len(front)<18 or score>front[-1]['score']:
                            front.append(v);front.sort(key=lambda z:-z['score']);del front[18:]
            final=[]
            for v in front:
                idx=v['geometry_index'];mm=v['coupon']['length_mm'];j=v['coupon']['segments'];flip=v['reverse']
                d=replace(build(SHAPES[idx],mm,j,eff,nat,high,rn,reverse=flip),native_mux_db=0.,reset_high_db=rh,reset_fraction_error=.02 if j>1 else 0.)
                tp,ti=walks(d);fgrid=(np.arange(F)-(F-1)/2)*pitch/1000;ex=exact_native(SHAPES[idx],mm/j,F,pitch,flip)
                e=float(np.max(abs(ex-np.sinc((tp*fgrid[None,:]+(tp-ti)*fgrid[:,None])/j))))
                if e>.18:continue
                penalty,largest=weak_cost(F,pitch,V,d,v['passive_return'],True);score=strength(d,pitch)*10**(-cold(d)[0]*V/10)/penalty
                final.append(dict(v,score=float(score),mean_mask_power_cost=penalty,worst_inverse_column_power=largest,exact_vs_linear_max_amplitude=e,
                    unwanted_SH_field_upper=parasite_bound(SHAPES[idx],mm/j,2*half)))
            final.sort(key=lambda z:-z['score']);remaining=[];idset=set()
            # Publish distinct active geometry and orientation options.
            for v in final:
                key=(v['geometry_index'],v['reverse'],v['clock'],v['coupon']['segments'],v['second_etch_allowed'])
                if key not in idset:remaining.append(v);idset.add(key)
            prev[tag]=dict(coarse_evaluations=total,finalists=remaining[:6]);tmp=out.with_suffix('.tmp');tmp.write_text(json.dumps(prev,separators=(',',':'))+'\n');tmp.replace(out)
            print(tag,total,[(round(z['score'],5),round(z['mean_mask_power_cost'],2),z['second_etch_allowed']) for z in remaining[:3]],flush=True)
if __name__=='__main__':run()
