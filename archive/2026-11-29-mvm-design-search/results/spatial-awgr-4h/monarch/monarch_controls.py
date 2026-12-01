"""Exact block-rank and serial-factor architecture controls at matched source and ASE.

Physical entries here are optimistic modal bounds. The spatial rotating tile
family has a separate finite depleted replay. These controls grant perfect
linear spatial routing, passive lossless temporal addition and zero crossings.
"""
import csv,json,sys
from pathlib import Path
from itertools import product
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'monarch-8x8-1h'/'algebra'))
from verify import singular_blocks,complete_pivot,archived_factors,orthogonal_svd,relerr,sensitivity,matprod,targets
from tile_packet import HPJ


def additive(w,m):
    n=len(w);p=n//m;assert m==p
    native=np.arange(n).reshape(m,p).T
    A=np.zeros((m,p,m,m));B=np.zeros_like(A)
    for q in range(p):
        for i in range(p):
            u,z,v=np.linalg.svd(w[q*m:(q+1)*m,native[i]],full_matrices=False)
            route=(q-i)%p
            for t in range(m):
                A[t,i,route]=np.sqrt(z[t])*v[t];B[t,q,:,route]=np.sqrt(z[t])*u[:,t]
    x=np.eye(n)[native];bank=np.zeros_like(w);errs=[]
    for a,b in zip(A,B):
        mid=a@x
        routed=np.empty_like(mid);i,k=np.indices((p,m));routed[(i+k)%p,k]=mid
        bank+=(b@routed).reshape(n,n);errs.append(relerr(bank,w))
    return A,B,errs


def bounds(w,A,B,*,sigma=.1,brightness=180000.,nsp=1.,slope=.032,reads=96,mid_db=0.,parallel=False):
    n=len(w);m=len(A);W2=np.linalg.norm(w)**2
    an=(A*A).sum(axis=(1,2,3));bn=(B*B).sum(axis=(1,2,3))
    # Current matched 96-column reservoir model gives a lower bound when
    # undepleted. The cold matrix bypasses the reuse input directional tap.
    rho=(1+(reads-1)*(1-.85*10**(-1.08/20))**2)/(reads*(1-.85**2)) if reads>1 else 1.
    Cp=rho/(slope*.25);E=brightness*HPJ/.121
    if parallel:an=an*m;bn=bn*m
    mid=10**(mid_db/10);bn=bn*mid
    best=None
    # Balance each rank term's two factors. With homogeneous component gains,
    # balanced singular pairs have equal left/right Frobenius norm on each term.
    for g1,g2 in product(np.arange(0,30.01,.5),np.arange(20,30.01,.5)):
        G1,G2=10**(g1/10),10**(g2/10)
        endnoise=nsp*(G2-1)*n/(brightness*W2)
        remain=sigma**2-endnoise
        if remain<=0:continue
        c=(Cp/G1+E*(1-1/G1))*an;d=Cp/G2*bn
        nu=nsp*(G1-1)*bn/(brightness*W2)
        valid=an>1e-24
        x=np.ones(m);x[valid]=np.sqrt(d[valid]/c[valid])
        noise=np.sum(nu[valid]/x[valid]);x[valid]*=max(1.,noise/remain)
        # Pump terms grant a lossless idler accumulator and a separate freely
        # calibrated effective mid SOA for every active local spatial record.
        pump1=Cp/G1*np.sum(an*x);pump2=Cp/G2*np.sum(bn/x)
        soa1=E*(1-1/G1)*np.sum(an*x);soa2=E*(1-1/G2)*W2
        ase1=HPJ/.121*n*m*nsp*(G1-1);ase2=HPJ/.121*n*nsp*(G2-1)
        e=(pump1+pump2+soa1+soa2+ase1+ase2)*1000/n**2
        if best is None or e<best['optimistic_fJ_MAC']:
            best=dict(optimistic_fJ_MAC=e,middle_gain_db=g1,output_gain_db=g2,
                      modeled_noisefloor=(endnoise+np.sum(nu[valid]/x[valid]))**.5,
                      pump1_pJ=pump1,pump2_pJ=pump2,mid_SOA_pJ=soa1,out_SOA_pJ=soa2,ase_pJ=ase1+ase2,
                      factor_balance_rms_x2=float(np.mean(x)),nonlinear_banks_per_term=2,guide_transits=2*m*m,
                      lower_bound_grants='lossless idler accumulation; ideal native single-shot local dense engines; no depletion/finite guard/clipping; homogeneous full-band SOAs with independent ASE')
    return best


def serial_modal(w,fac,*,nsp=1.,slope=.032,reads=96,brightness=180000.,gdb=12.,route_loss=0.):
    n=len(w);d=len(fac);rho=(1+(reads-1)*(1-.85*10**(-1.08/20))**2)/(reads*(1-.85**2)) if reads>1 else 1.
    G=10**(gdb/10);K=rho/(slope*.25);E=brightness*HPJ/.121
    # Whole-bank gain gauges normalize output field Frobenius norm to sqrt(N)
    # after every factor. Earlier rank collapses are legal on singular targets.
    x=np.eye(n);steps=[];amps=[];norms=[]
    for f in fac:
        x=f@x;lo=np.linalg.norm(x)/np.sqrt(n)
        if lo<1e-14:return None
        norms.append(lo)
    fees=[];prev=1.
    for i,(f,cf) in enumerate(zip(fac,norms)):
        level=(1/cf if i<d-1 else 1.);ff=f*level/prev;prev=level
        steps.append(ff);fees.append(np.linalg.norm(ff)**2)
    prefix=np.eye(n);after=np.zeros_like(w);noise=0.;stim=0.;pad=10**(route_loss/10)
    for f in steps:
        prefix=f@prefix;stim+=E*(1.-1/G)*np.linalg.norm(prefix)**2
    # Modal independent complex ASE emitted at every stage and propagated
    # through ALL subsequent actual singular values, using covariance algebra.
    cov=np.zeros_like(w)
    for f in steps:cov=f@cov@f.T+nsp*(G-1)/brightness*np.eye(n)
    pump=K*np.sum(fees)*pad/G;ase=d*n*nsp*(G-1)*HPJ/.121
    return dict(gain_db=gdb,bank_count=d,direct_product_basis_error=relerr(matprod(steps),matprod(fac)),
                conditional_program_fJ_MAC=(pump+stim+ase)*1000/n**2,
                pump_pJ=pump,SOA_stimulated_pJ=stim,SOA_ASE_pJ=ase,
                noise_rms=(np.trace(cov)/np.linalg.norm(w)**2)**.5,
                peak_intermediate_norm=max(norms),scaled_frobenius_norm_sum=float(sum(fees)))


def main():
    out=[]
    for seed in [198274,1361,284603,911030]:
        for label,w in targets(seed).items():
            if seed!=198274 and label in ['all_positive','hard_rank_witness']:continue
            a,b,rel=additive(w,8)
            row=dict(seed=seed,kind=label,block_svd_errors=rel,arbitrary_basis_residual=rel[-1],
                    controllable_complex_taps=2*8*8**3,ideal_mid_AWGR=8,
                    one_matrix_entries=np.linalg.norm(w)**2)
            comp={}
            for slope,nsp,R,mid,parallel in product([.008,.032],[1.,2.3],[1,96],[0.,1.8],[False,True]):
                q=bounds(w,a,b,slope=slope,nsp=nsp,reads=R,mid_db=mid,parallel=parallel)
                comp[f'slope{slope} nsp{nsp} R{R} mid{mid} parallel{parallel}']=q
            row['additive_optimistic']=comp
            row['serial']={}
            for tag,fn in [('triangular',archived_factors),('stable_SVD_CSD',orthogonal_svd)]:
                f,actual=fn(w);physical=relerr(actual,w)
                q=[serial_modal(w,f,gdb=z) for z in [0.,6.,12.,18.,24.,28.,30.]]
                row['serial'][tag]=dict(compiled_basis_error=physical,perturbation=sensitivity(w,f),conditional_gauges=q)
            out.append(row)
            (HERE/'monarch-block-controls.json').write_text(json.dumps(out,indent=1,allow_nan=False))

if __name__=='__main__':main()
