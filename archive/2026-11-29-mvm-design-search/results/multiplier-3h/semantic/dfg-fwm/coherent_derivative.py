"""Coherent Richardson derivative of raw, optically supplied Bragg weights.
Data, the raw matrix mask and reference are split in known power ratios f.
Passive output vector d projects high Taylor orders away before one booster.
"""
from math import ceil,pi,sqrt
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from bs_modes import record,relative,BRIGHTNESS
from bs_maps import grid
from parametric import pack
from flat_envelope import timefield
from temporal_depletion import solve
from residue_time import data
from distribute import EU,stationary,RET


def project(f,order,powers='odd'):
    f=np.array(f);x=np.sqrt(f)*f
    high=(np.arange(order-1)*2+3) if powers=='odd' else (np.arange(order-1)+2)
    A=np.array([np.sqrt(f)*f**m for m in high]);v=x-(np.linalg.pinv(A)@A@x if len(A) else 0.)
    slope=np.linalg.norm(v);return (v/slope if slope>1e-15 else np.zeros_like(v)),slope


@lru_cache(10)
def design(arms,order,powers):
    if arms==1:return np.ones(1),np.ones(1),1.
    def objective(z):
        e=np.exp(np.r_[z,0.]);f=e/sum(e);return -project(f,order,powers)[1]
    zz=minimize(objective,np.linspace(-2,-.4,arms-1),method='Nelder-Mead',options={'maxiter':1200,'xatol':1e-11,'fatol':1e-11})
    e=np.exp(np.r_[zz.x,0.]);f=e/sum(e);d,r=project(f,order,powers)
    assert abs(np.linalg.norm(d)-1)<1e-10
    return f,d,r


def program(w,b,k,arms,order,powers,tree_loss):
    m,n=w.shape;g=grid(n,b,'coarse_output');D=2**int(np.ceil(np.log2(max(128,8*b*n))));f,d,r=design(arms,order,powers)
    eta=10**(-(1.3+2*tree_loss*ceil(np.log2(arms)))/10);eta_in=10**(-(.5+tree_loss*ceil(np.log2(arms)))/10);G=k*k*m/eta
    parts=[];H=[]
    for j in range(0,m,b):
        rows=w[j:j+b];nr=len(rows);raw=np.zeros((b,n),complex);lam=k*r*sqrt(nr);raw[:nr]=rows/lam
        spec=pack(raw,g);pn=timefield(spec,D);phase=np.exp(1j*np.angle(pn));h=sum(c*sqrt(frac)*np.sin(frac*abs(pn))*phase for frac,c in zip(f,d))
        q=(np.fft.fft(h)/D)[:n*b][g['idx']][:nr]*(lam/r);H.append(q);parts.append((nr/m,float(np.linalg.norm(spec)),pn,h))
    return dict(w=w,b=b,H=np.vstack(H),parts=parts,r=r,f=f,d=d,eta=eta,ti=eta_in,G=G)


def stage(z,x,pre,epi,life,phase_strength=0.,raw_phase=True):
    from kerr import full_coupled
    m,n=z['w'].shape;ws,ref=stationary(z['parts'],epi,life);g=len(ws);res=[];lin=[];minW=1;inv=0.;ew=er=0.;b=z['b'];f=z['f'];d=z['d']
    for j,(frac,norm,pn,h) in enumerate(z['parts']):
        D=len(pn);xp=np.fft.ifft(x,n=D,axis=1)*D;ds=sqrt(EU*frac*z['ti']*pre)*xp
        p=sqrt(ws[j])*pn/norm;q=np.full(D,sqrt(ref));v=np.zeros_like(ds,complex);wret=np.zeros_like(ds,complex);qret=np.zeros_like(ds,complex)
        for ff,dd in zip(f,d):
            u=sqrt(ff)
            if phase_strength:
                y,po,qo,iv=full_coupled(u*ds,u*p,u*q,pi/epi,phase_strength*pi/(2*epi))
            else:
                a,po,qo,iv,_=solve(u*abs(ds),u*abs(p),u*q,pi/epi);y=a*np.exp(1j*(np.angle(ds)+np.angle(p)));po=po*np.exp(1j*np.angle(p))
            v+=dd*y;wret+=u*po;qret+=u*qo;inv=max(inv,iv)
        nr=min(b,m-b*j);take=n-1+np.arange(nr)*n;exitgain=sqrt(z['G']/pre*z['eta']/z['ti']/EU)
        res.append(np.fft.fft(v,axis=1)[:,take]/D*exitgain);lin.append(np.fft.fft(h*ds,axis=1)[:,take]/D*exitgain)
        wmode=abs(np.mean(wret*np.conj(p),axis=1))**2/ws[j]**2;rmode=abs(np.mean(qret,axis=1))**2/ref
        ew+=ws[j]*(1+(life-1)*(1-RET*min(1.,np.mean(wmode))))/life;er+=min(1.,np.mean(rmode))/g;minW=min(minW,min(wmode))
    y=np.hstack(res);yl=np.hstack(lin);assert relative(yl,x@z['H'].T)<2e-6
    h=min(8,g*life);r=ref*(h+(g*life-h)*(1-RET*er))/life
    amp=EU*((pre-1)*np.mean(np.sum(abs(x)**2,axis=1))+(1-pre/z['G'])*np.mean(np.sum(abs(y)**2,axis=1)))/.121
    return y,dict(total_pj=(ew+r)/.25+amp,amp_pj=amp,reference_pj=ref,max_per_physical_guide_mean_mw=max(f)*(max(ws)+ref)/.04,
                 max_total_split_pumps_mw=float((max(ws)+ref)/.04),min_matched_weight=float(minW),invariants=inv)


def run(n,m,b,k,arms,order,powers,tree_loss,case,epi,life,phase_strength=0.):
    w,v,x=data(n,m,1,case);a=program(w,b,k,arms,order,powers,tree_loss);d=program(v,b,k,arms,order,powers,tree_loss)
    pre=max(1.,a['G']/100,d['G']/100);y,r=stage(a,x,pre,epi,life,phase_strength);z,q=stage(d,y,pre,epi,life,phase_strength);truth=x@w.T@v.T
    per=np.sum(abs(z-truth)**2,axis=1);nsp=1.58
    Q=lambda a:nsp*((pre-1)/pre)*(a['H']@a['H'].conj().T)+nsp*(a['G']/pre-1)*np.eye(a['H'].shape[0])
    cov=d['H']@Q(a)@d['H'].conj().T+Q(d);nv=np.trace(cov).real/BRIGHTNESS
    return dict(n=n,m=m,b=b,k=k,arms=arms,order=order,high_order_family=powers,kerr_scale=phase_strength,case=case,epi=epi,weight_life=life,
         f=[float(x) for x in a['f']],d=[float(x) for x in a['d']],linear_field_efficiency=a['r'],relative_power_gain_penalty_same_drive_db=float(-20*np.log10(a['r'])),
         basis_exchange_only=relative(d['H']@a['H'],v@w),loaded_regular=relative(z[:-1],truth[:-1]),loaded_stress=relative(z[-1],truth[-1]),
         max_test_with_exchange_ASE=float(np.max(np.sqrt((per+nv)/np.sum(abs(truth)**2,axis=1)))),
         burst_partial_fj_mac=(r['total_pj']+q['total_pj'])*1000/(2*n*m),max_physical_mean_mw=max(r['max_per_physical_guide_mean_mw'],q['max_per_physical_guide_mean_mw']),
         max_device_gain_db=float(10*np.log10(max(pre,a['G']/pre,d['G']/pre))),source_masks_native_addresses=b*max(n,m),
         first_primary_core_guides_parallel=arms*ceil(m/b),first_nonlinear_visits=arms*ceil(m/b),first_useful_mac_per_visit=n*m/(arms*ceil(m/b)),
         splitter_and_output_coupler_levels=2*ceil(np.log2(arms)),control_tree_loss_each_level_db=tree_loss,first=r,second=q)


def main():
    rows=[]
    for n,m,b in ((16,16,2),(23,31,2),(32,32,3),(64,64,2)):
        for ca in (('dense','ones') if n==m else ('dense',)):
            for arms,q in ((1,1),(2,2),(3,3)):
                for k,ep,life in ((1.65,1.,17),(2.5,1.,17),(4.,1.,17),(2.5,1.,1),(.95,.3,17)):
                    rows.append(run(n,m,b,k,arms,q,'odd',.15,ca,ep,life))
    record(35,parent=[12,18],name='Passive parallel multi-exposure derivative of native raw optical weights with fully loaded paired-pump arms',
       hypothesis='Parallel portions of a common raw optical matrix mask, data and reference provide different known exposures of the identical local FWM flow. A coherent signed combiner can cancel leading nonlinear terms for every W and every X without an electronic W-specific nonlinear precompiler.',
       construction='For L waveguides split all three input fields in power fractions f. The three-operand, initially empty idler FWM flow is homogeneous: an arm emits sqrt(f) F(f γ; data,writer,reference). Combine its outputs coherently with real unit vector d. Choose d along the projection of sqrt(f)f onto the subspace orthogonal to sqrt(f) f³, sqrt(f) f⁵ etc. Optimize f once per architecture to maximize derivative efficiency ρ. All raw complex mask teeth enter linearly and proportional to W after one fixed kappa/geometry scale. Sign/delay apply only to the final branch combiner. Return pumps through inverse splitters and evaluate matched-mode survival on the actual loaded fields. Each row group still needs each weighted optical mask freshly or for the same 17 independent columns.',
       falsifier='Compare one raw arm and two/three extrapolation arms at fixed effective small-signal field gain. This necessarily increases the incident full-program control product by 1/ρ; at fixed incident drive the compensating gain penalty is −20log10ρ dB. Verify all basis responses analytically and on independent rectangular weights, then integrate four coupled Manley–Rowe fields for ordinary and bounded high-crest vectors. If the exposure becomes too strong, global Taylor cancellation near zero cannot guarantee accuracy.',
       constraints='Independent FWM arms or multiplied guide time, passive signed output coupler, pump split/return trees and group native compactor. 0.15dB per splitting/recombining level, ordinary per-group route/guide loss and +20dB per physical booster. Cold vs held mask and delayed mono source priced. No W-specific nonlinear preprocessing is used; raw optical weight addresses must be physically packed as in direct multirow designs. Direct incident optical weights, reference acquisition and differential phase stabilization across arms remain support costs. This experiment solves exchange-only FWM; even-order Kerr terms require different cancellation conditions and explicit testing.',tested=rows)
if __name__=='__main__':main()
