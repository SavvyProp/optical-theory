"""As-built differential flight and QPM sensitivity of the actual laid-out coupon.

Tolerances below are declared engineering stresses. Each sample carries a wafer
film error, common width/etch bias, independent local bias for each physical
passive segment and active section, and a small physical-length error. These
numbers quantify the trim required by the previously assumed few-fs residual.
"""
from pathlib import Path
import argparse,json
import numpy as np
from stationary_returns import mode,C,CENT,SHAPES
from scipy.linalg import svdvals
HERE=Path(__file__).resolve().parent

def beta(w,h,e,order,carrier):
    lam=299.792458/carrier;sol=mode(lam,w,h,e,order)
    if sol is None:raise ValueError('mode cutoff')
    return 2*np.pi*sol[0][0]/(lam/1000)

def optical(w,h,e):
    dd=.08;nc=[]
    for m in (0,1):nc.append(C*(beta(w,h,e,m,CENT+dd)-beta(w,h,e,m,CENT-dd))/(4*np.pi*dd))
    return np.array(nc)

def cond(F,L,V,pitch,deltaps,idlercommon,retimed=True,walkbins=None):
    # Full independent f-by-(visit,site) matrix for broadband g=1. Exact for
    # calibrated constant delay and no GDD. A companion check includes QPM.
    a,t=np.meshgrid(np.arange(L),np.arange(V));a,t=a.ravel(),t.ravel()
    tau=t/(walkbins or F)+a/L+t*deltaps[a]*pitch/1000+(0 if retimed else V*idlercommon[a]*pitch/1000)
    A=np.exp(2j*np.pi*np.outer(np.arange(F),tau))/np.sqrt(len(t));k=svdvals(A)
    return float(k[0]/max(1e-16,k[-1])),float(np.mean(1/np.maximum(k,1e-16)**2))

def samples(q,count,st,seed,whole_die=False):
    r=q['passive_return'];d=q['coupon'];geo=SHAPES[q['geometry_index']];F=q['F'];L=q['L'];pitch=q['pitch'];V=F//L
    rg=np.random.default_rng(seed);a_w=r['active_width_um'];a_h=r['thickness_um'];a_e=r['active_etch_um'];s,i=r['signal_mode'],r['idler_mode']
    sections=[(z['width_um'],z['etch_um'],z['length_mm'],False) for z in r['width_segments']]+[(a_w,a_e,d['length_mm'],True)]
    nom=[optical(w,a_h,e) for w,e,_,_ in sections]
    passive=np.array(nom[:-1]);pair=None
    for j in range(len(passive)):
        for k in range(j+1,len(passive)):
            M=np.array([[passive[j,i],passive[k,i]],[passive[j,s]-passive[j,i],passive[k,s]-passive[k,i]]])
            if pair is None or abs(np.linalg.det(M))>pair[0]:pair=(abs(np.linalg.det(M)),M)
    B=q['h']**2*L if whole_die else L;k0=geo['grating_wavevector_per_mm'];vals=[]
    for n in range(count):
        film,width,etch=rg.normal(size=3)*np.asarray(st[:3])*.001;errors=[]
        for ch in range(B):
            a=0.;b=0.;dk=0.
            try:
                for (w,e,length,active),zero in zip(sections,nom):
                    dh=a_h+film+rg.normal(0,.0005);dw=w+width+rg.normal(0,st[3]*.001)
                    de=dh if abs(e-a_h)<1e-6 else min(dh,e+etch+rg.normal(0,st[4]*.001));dn=optical(dw,dh,de)-zero
                    a+=length*(dn[s]-dn[i])/C/(d['segments'] if active else 1);b+=length*dn[i]/C
                    if active:dk=beta(dw,dh,de,1,2*CENT)-beta(dw,dh,de,0,CENT)-beta(dw,dh,de,1,CENT)-k0
                b+=rg.normal(0,.00035)*2.2/C;errors.append([a,b,dk])
            except ValueError:break
        if len(errors)!=B:
            vals.append(dict(cutoff=True));continue
        err=np.array(errors).T;de,di,dk=err;phase=dk*d['length_mm']/d['segments']/(2*np.pi)
        select=lambda visits,walk:tuple(map(max,zip(*(cond(F,L,visits,pitch,de[j:j+L],di[j:j+L],walkbins=walk) for j in range(0,B,L)))))
        base=select(V,F)
        stroke=float(np.max(abs(np.linalg.solve(pair[1],-C*np.stack([di,de]))))*1000) if pair and pair[0]>1e-10 else None
        # A fixed F-native external comb can tolerate extra program columns.
        # The new walk bins here are implemented by a redesigned passive flight.
        c25=select(V+max(1,round(.25*V)),L*(V+max(1,round(.25*V))))
        c50=select(V+max(1,round(.5*V)),L*(V+max(1,round(.5*V))))
        vals.append(dict(cutoff=False,required_two_length_permanent_trim_um=stroke if stroke is not None else 0.,peak_absolute_differential_fs=float(np.max(abs(de))*1000),common_differential_fs=float(np.mean(de)*1000),
            rms_interguide_differential_fs=float(np.std(de)*1000),range_total_idler_travel_ps=float(np.ptp(di)*V),
            peak_abs_idler_per_lap_ps=float(np.max(abs(di))),center_fixed_grating_worst_power=float(min(np.sinc(phase)**2)),
            center_mismatch_per_mm=float(np.mean(dk)),weak_program_power_gain_dB=float(10*np.log10(base[1])),condition=base[0],
            oversampled25_program_power_gain_dB=float(10*np.log10(c25[1])),oversampled50_program_power_gain_dB=float(10*np.log10(c50[1]))))
    ok=[q for q in vals if not q['cutoff']]
    stats={k:list(map(float,np.quantile([v[k] for v in ok],[.05,.5,.95]))) for k in ok[0] if k!='cutoff'} if ok else {}
    return dict(draws=count,physical_sites_per_draw=B,dual_length_trim_available=bool(pair is not None and pair[0]>1e-10),guided_fraction=len(ok)/count,stress_nm=dict(film=st[0],common_width=st[1],common_etch=st[2],local_width=st[3],local_etch=st[4]),p05_p50_p95=stats)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='stationary-fabrication');ap.add_argument('--source',default='joint-wide-guards');ap.add_argument('--cases',nargs='+',required=True)
    ap.add_argument('--whole-die',action='store_true');ap.add_argument('--samples',type=int,default=384);ap.add_argument('--ranks',nargs='+',type=int,default=[0,1]);a=ap.parse_args();out={}
    docs=json.load((HERE/(a.source+'.json')).open())
    for key in a.cases:
      for rank in a.ranks:
       q=docs[key]['finalists'][rank]
       for stress in [(1.,2.,1.,.5,.5),(3.,5.,3.,2.,1.5),(5.,10.,5.,3.,2.)]:
        y=samples(q,a.samples,stress,170691,a.whole_die);out[key+f':{rank}:'+','.join(map(str,stress))]=dict(card=key,geometry_index=q['geometry_index'],rank=rank,**y)
        (HERE/(a.name+'.json')).write_text(json.dumps(out,separators=(',',':'))+'\n')
        print(key,rank,stress,y['guided_fraction'],y['p05_p50_p95'].get('peak_absolute_differential_fs'),flush=True)
if __name__=='__main__':main()
