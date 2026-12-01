"""Synthesize a passive return with fabrication sensitivities in its constraints.

The lengths solve the same two group-flight equations as the nominal return.
Additional minimax rows penalize both common signed differential-delay slopes
and worst-sign local contributions under explicit width, film and etch errors.
"""
import argparse,json
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from stationary_returns import SHAPES,C,dispersion
from return_lp import building
from fabrication import optical,beta,CENT,samples
from joint_coupon_search import weak_cost
from bus_material import ModalCoupon,strength,cold
HERE=Path(__file__).resolve().parent

@lru_cache(maxsize=20000)
def derivatives(w,h,e):
    gap=.0005
    def values(a,b,c):
        c=b if abs(h-e)<1e-6 else min(b,c)
        n=optical(a,b,c)
        k=beta(a,b,c,1,2*CENT)-beta(a,b,c,0,CENT)-beta(a,b,c,1,CENT)
        return np.r_[n,k]
    cols=[]
    for d in ([gap,0,0],[0,gap,0],[0,0,gap]):
        z=np.array([w,h,e]);v=np.array(d);cols.append((values(*(z+v))-values(*(z-v)))/(2*gap)/1000)
    return np.stack(cols,axis=1)    # d(ng and mismatch)/dnm

def solve(q,stress=(2.,1.,1.,.5,.5),weight=1.,walk=None):
    ret=q['passive_return'];idx=q['geometry_index'];d=ModalCoupon(**q['coupon']);F=q['F'];pitch=q['pitch'];V=F//q['L'];L=d.length_mm
    w,h,e=(SHAPES[idx][s] for s in ('width_um','height_um','etch_um'));sm,im=ret['signal_mode'],ret['idler_mode'];half=(F-1)*pitch/2000
    dt=1000/pitch/(walk or F);clock=q['clock'];aux=ret['auxiliary_mm'];ax=np.linspace(-half,half,9);act=dispersion(w,h,e,half)
    active=act[1][:,None]*.5*(2*np.pi*ax)**2+act[2];ad=derivatives(w,h,e)
    prep=[]
    for rw,re,n,gd,hi in building(h,e,half,True,5.2):
        try:v=derivatives(rw,h,re)
        except ValueError:continue
        prep.append((rw,re,n,gd,hi,v))
    if len(prep)<2:return None
    ng=np.stack([a[2] for a in prep]);alpha=np.stack([a[3] for a in prep]);higher=np.stack([a[4] for a in prep]);dv=np.stack([a[5] for a in prep])
    ph=alpha[:,:,None]*.5*(2*np.pi*ax)**2+higher
    eq=np.stack([ng[:,im],ng[:,sm]-ng[:,im]]);bq=np.array([C*clock-act[0][im]*L-2.2*aux,C*dt-(act[0][sm]-act[0][im])*L/d.segments])
    mat=[ph.reshape(len(prep),-1).T];off=[active.ravel()*L]
    # Conservative independent axes for repeatable wafer bias and local
    # width/etch scatter. The frequencies of the native comb convert errors
    # in differential flight to physical phase error.
    shift=dv[:,sm,:]-dv[:,im,:];dact=ad[sm]-ad[im];k=2*np.pi*(F*pitch/1000)*weight/C
    mat.append((shift*np.array(stress[:3])*k).T);off.append(dact*L/d.segments*np.array(stress[:3])*k)
    mat.append((abs(shift[:,[0,2]])*np.array(stress[3:])*k).T);off.append(abs(dact[[0,2]])*L/d.segments*np.array(stress[3:])*k)
    M=np.vstack(mat);B=np.concatenate(off);A=np.vstack((M,-M));b=np.r_[-B,B];A=np.column_stack((A,-np.ones(len(b))))
    sol=linprog(np.r_[np.full(len(prep),1e-8),1.],A_ub=A,b_ub=b,A_eq=np.column_stack((eq,[0,0])),b_eq=bq,bounds=(0,None),method='highs')
    if not sol.success:return None
    ll=sol.x[:-1];keep=np.flatnonzero(ll>.005)
    if min(ll[keep])<.05:return None
    p_total=active*L+np.einsum('k,kmt->mt',ll,ph);g_total=act[1]*L+ll@alpha
    result=dict(ret,robustness_objective_weight=weight,width_segments=[dict(width_um=prep[i][0],etch_um=prep[i][1],length_mm=float(ll[i])) for i in keep],
              etch_tiers=len({e}|{prep[i][1] for i in keep}),minimum_length_among_active_segments_mm=float(min(ll[keep])),
              shared_return_total_mm=float(sum(ll)),physical_total_mm=float(sum(ll)+aux+L),required_delay_ps=dt,
              achieved_signal_minus_idler_ps=float(((act[0][sm]-act[0][im])*L/d.segments+ll@(ng[:,sm]-ng[:,im]))/C),
              achieved_idler_total_ps=float((act[0][im]*L+2.2*aux+ll@ng[:,im])/C),
              low_mode_group_phase_samples_rad=p_total[[sm,im]].tolist(),signal_gdd_ps2=float(g_total[sm]),idler_gdd_ps2=float(g_total[im]),
              max_group_curvature_phase_rad=float(np.max(abs(p_total))),higher_order_phase_bound_per_lap_rad=float(np.max(abs(act[2]*L+np.einsum('k,kmt->mt',ll,higher)))))
    sensitivity=(dact*L/d.segments+ll@shift)/C*1000
    result['common_differential_fs_per_nm_width_film_etch']=sensitivity.tolist();result['active_center_mismatch_per_mm_per_nm_width_film_etch']=ad[2].tolist()
    return result

def run():
    ap=argparse.ArgumentParser();ap.add_argument('--source',default='joint-wide-guards');ap.add_argument('--cases',nargs='+',required=True);ap.add_argument('--name',default='robust-coupons');a=ap.parse_args()
    d=json.load((HERE/(a.source+'.json')).open());out={};stats={}
    for key in a.cases:
        all_=[]
        for rank,q in enumerate(d[key]['finalists'][:4]):
            mat=ModalCoupon(**q['coupon'])
            for weight in (.25,.6,1.5,3.,7.,15.):
                r=solve(q,weight=weight)
                if r is None:continue
                infl,cond=weak_cost(q['F'],q['pitch'],q['F']//q['L'],mat,r,True)
                s=strength(mat,q['pitch'])*10**(-cold(mat)[0]*q['F']/q['L']/10)/infl
                data=samples(dict(q,passive_return=r),48,(1.,2.,1.,.5,.5),52877)
                quant=data['p05_p50_p95'];merit=s*10**(-min(70,quant['weak_program_power_gain_dB'][1]+.3*quant['weak_program_power_gain_dB'][2])/10)
                all_.append(dict(q,original_rank=rank,passive_return=r,mean_mask_power_cost=infl,score=s,asbuilt_merit=merit,fabrication_MC=data))
        ordered=sorted(all_,key=lambda k:-k['asbuilt_merit']);out[key]=dict(finalists=ordered[:12],coarse_evaluations=len(all_))
        (HERE/(a.name+'.json')).write_text(json.dumps(out,separators=(',',':'))+'\n');print(key,len(all_),[(x['original_rank'],round(x['score'],4),round(x['asbuilt_merit'],4)) for x in ordered[:3]],flush=True)
if __name__=='__main__':run()
