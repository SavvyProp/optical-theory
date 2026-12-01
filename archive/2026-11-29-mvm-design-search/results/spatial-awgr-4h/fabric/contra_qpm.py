"""Exact finite square-wave grating integral for bidirectional PPLN bank pairs.

All independent signal/idler carrier pairs are checked for each propagation
direction and every allowed guided horizontal pump product. Domain duty factors
include unequal positive/negative lengths. A grid check is repeated at
sub-tooth detunings for selected finalists to bound accidental order matching.
"""
from functools import lru_cache
from pathlib import Path
import argparse,json
import numpy as np
from stationary_returns import SHAPES,mode,CENT

HERE=Path(__file__).resolve().parent

def integral(k,x0,x1):
    return (x1-x0)*np.exp(.5j*(x0+x1)*k)*np.sinc((x1-x0)*k/(2*np.pi))

def grating(k,length,period,duty):
    n=int(np.floor(length/period));tail=length-n*period
    a=integral(k,0,duty*period)-integral(k,duty*period,period)
    th=np.remainder(k*period+np.pi,2*np.pi)-np.pi
    elastic=np.exp(.5j*(n-1)*th)*n*np.sinc(n*th/(2*np.pi))/np.sinc(th/(2*np.pi))
    rest=integral(k,0,min(tail,duty*period))-integral(k,min(tail,duty*period),tail)
    return (a*elastic+np.exp(1j*n*th)*rest)/length

def cache_beta(idx,carrier,det,m):
    w,h,e=[SHAPES[idx][k] for k in ('width_um','height_um','etch_um')]
    z=[]
    for f in np.ravel(det):
        lam=299.792458/(carrier+f);v=mode(lam,w,h,e,m)
        z.append(np.nan if v is None else 2*np.pi*v[0][0]/(lam/1000))
    return np.asarray(z).reshape(np.shape(det))

def panel(idx,length,F,pitch,duty=.5,subgrid=1,all_harmonics=True,full=False):
    g=SHAPES[idx];f=(np.arange((F-1)*subgrid+1)/subgrid-(F-1)/2)*pitch/1000;nf=len(f);hi=(np.arange(2*nf-1)/subgrid-(F-1))*pitch/1000
    hl=np.add.outer(np.arange(nf),np.arange(nf));period=g['period_um']/1000;kw=g['grating_wavevector_per_mm']
    norm=abs(grating(kw,length,period,duty));b0=[cache_beta(idx,CENT,f,k) for k in (0,1)]
    rows=[];M={}
    wanted={'high':1,'a':0,'b':1,'signed_overlap_ratio':1.}
    opts=[wanted,*g['parasites']] if all_harmonics else [wanted]
    for q in opts:
        m,fa,fb=[q[k] for k in ('high','a','b')]
        # Directional signal and idler are independent optical fields. Include
        # both orderings even for reciprocal pairings when their mode differs.
        bh=cache_beta(idx,2*CENT,hi,m)[hl]
        for sa,sb in [(1,1),(1,-1),(-1,1),(-1,-1)]:
            mismatch=bh-sa*b0[fa][None,:]-sb*b0[fb][:,None]
            H=q['signed_overlap_ratio']*grating(mismatch,length,period,duty)/norm
            if (m,fa,fb)==(1,0,1):M[(sa,sb)]=H
            A=abs(H);valid=np.isfinite(A)
            if not valid.any():continue
            role='intended' if (m,fa,fb,sa,sb)==(1,0,1,1,1) else 'mixed-direction' if (sa,sb)!=(1,1) else 'copropagating-parasite'
            ii=np.unravel_index(np.nanargmax(A),A.shape)
            rows.append(dict(high_mode=m,low_modes=[fa,fb],wavevector_signs=[1,sa,sb],role=role,
                        peak=float(np.nanmax(A)),rms=float(np.sqrt(np.nanmean(A*A))),p99=float(np.nanquantile(A,.99)),
                        peak_tooth_pair=[float(ii[1]/subgrid),float(ii[0]/subgrid)],local_beta_to_grating=float(abs(mismatch[ii]/kw)),
                        valid_grid_fraction=float(valid.mean())))
    return (rows,M) if full else rows

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--sources',nargs='+',default=['joint-wide-guards']);ap.add_argument('--name',default='counterpropagating-qpm');ap.add_argument('--subgrid',type=int,default=1);ap.add_argument('--ranks',type=int,default=3);a=ap.parse_args()
    out=HERE/(a.name+'.jsonl');done={tuple(q['key']) for l in out.open() for q in [json.loads(l)]} if out.exists() else set()
    for src in a.sources:
     for name,doc in json.load((HERE/(src+'.json')).open()).items():
      for j,q in enumerate(doc['finalists'][:a.ranks]):
       for d in [.50,.48,.45]:
        idx=q['geometry_index'];length=q['coupon']['length_mm']/q['coupon']['segments'];F=q['F'];pitch=q['pitch'];key=(src,name,j,d,a.subgrid)
        if key in done:continue
        rr=panel(idx,length,F,pitch,d,a.subgrid)
        calc=lambda rs,metric:max((z[metric] for z in rs),default=0)
        mix=[z for z in rr if z['role']=='mixed-direction'];pum=[z for z in mix if tuple(z['low_modes'])==(0,1) and z['high_mode']==1]
        row=dict(key=key,idx=idx,F=F,pitch=pitch,active_segment_mm=length,used_high_contra_peak_field=calc(pum,'peak'),used_high_contra_rms_field=calc(pum,'rms'),
                any_high_contra_peak_field=calc(mix,'peak'),any_high_contra_rms_field=calc(mix,'rms'),all=rr)
        with out.open('a') as f:f.write(json.dumps(row,separators=(',',':'))+'\n')
        print(key,round(row['used_high_contra_peak_field'],4),round(row['any_high_contra_peak_field'],4),flush=True)
if __name__=='__main__':main()
