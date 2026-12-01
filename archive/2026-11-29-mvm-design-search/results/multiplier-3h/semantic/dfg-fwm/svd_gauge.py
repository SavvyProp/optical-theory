"""Optimize SVD singular-vector gauge and ordering for a physical N-way mixer.

U Σ V† is invariant when singular triplets are jointly reordered and given
opposite phases. These choices change the native eigenprojector hardware cost.
"""
from math import pi
import numpy as np
from scipy.optimize import linear_sum_assignment
from nway import eigenprogram
from loaded_nway import one
from composite import targets
from bs_modes import relative,record


def construct(raw,perm,phase):
    U,s,V=raw;r=len(s);u=U.copy().astype(complex);v=V.copy().astype(complex)
    u[:,:r]=U[:,perm]*phase
    v[:r]=np.conj(phase)[:,None]*V[perm,:]
    return u,s[perm],v


def proxy(U,V):
    area=drift=0.;nvis=0
    for op in (U,V):
        _,ps=eigenprogram(op)
        for theta,v in ps:
            D=abs(v)**2;dr=np.sqrt(max(0,np.sum(D**3)-sum(D**2)**2))
            area+=theta;drift+=theta**3*dr;nvis+=1
    # Relative weights set the search preference. This is a ranking proxy for
    # correction difficulty; it is not an upper bound on physical error.
    return float(area+.24*drift),float(area),float(drift),nvis


def compile_gauge(w,method,seed=412):
    raw=np.linalg.svd(w,full_matrices=True);U,s,V=raw;r=len(s);base=np.arange(r)
    onephase=np.ones(r,complex);rng=np.random.default_rng(seed);pool=[(base,onephase)]
    if method!='raw':
        # maximize Re Tr(U')+Re Tr(V') using assignment and optimal per-triplet phase
        weights=U[:r,:r]+np.conj(V[:r,:r].T);ii,kk=linear_sum_assignment(-abs(weights));p=kk[np.argsort(ii)]
        d=np.exp(-1j*np.angle(weights[np.arange(r),p]));pool.append((p,d))
    if method in ('library','optimized'):
        for _ in range(18):
            p=rng.permutation(r);d=np.exp(1j*rng.uniform(-pi,pi,r));pool.append((p,d))
    if method=='hungarian':pool=pool[-1:]
    best=None
    def assess(p,d):
        u,sv,v=construct(raw,p,d);metrics=proxy(u,v)
        return (metrics[0],p.copy(),d.copy(),metrics,(u,sv,v))
    for p,d in pool:
        ans=assess(p,d)
        if best is None or ans[0]<best[0]:best=ans
    if method=='optimized':
        for step in range(54):
            p=best[1].copy();d=best[2].copy();a,b=rng.choice(r,2,replace=False)
            if step%3==0:p[a],p[b]=p[b],p[a]
            else:d[a]*=np.exp(1j*rng.choice([-.4,.4,-1.,1.,pi]))
            ans=assess(p,d)
            if ans[0]<best[0]:best=ans
    u,sv,v=best[-1];assert relative((u[:,:r]*sv)@v[:r],w)<1.e-11
    return best[-1],dict(proxy_value=best[3][0],phase_area=best[3][1],commutator_proxy=best[3][2],nonzero_spectral_pumps=best[3][3])


def case(n,m,kind,method,correction='strang2',e=1.):
    w,v=targets(n,m,kind);p,a=compile_gauge(w,method);q,d=compile_gauge(v,method,seed=176)
    rg=np.random.default_rng(83);x=rg.normal(size=(7,n))+1j*rg.normal(size=(7,n));x=np.vstack([x,np.ones(n)])
    ty=x@w.T;tz=ty@v.T;sc=np.maximum.reduce([np.max(abs(xx),axis=1) for xx in (x,ty,tz)])
    x/=np.maximum(1.,sc)[:,None];tz=x@w.T@v.T
    y,_,h,rs,ae=one(w,x,correction,e,.4,12,p);z,_,k,ss,be=one(v,y,correction,e,.4,12,q);ops=rs+ss
    return dict(n=n,m=m,kind=kind,gauge=method,correction=correction,epi=e,
        first=a,second=d,actual_total_visits_pair=sum(i['visits'] for i in ops),
        cold_pump_amp_fj_mac=(sum(i['pump_pj']/.25+i['amp_wall_pj'] for i in ops)+ae+be)*1000/(2*n*m),
        undepleted_basis=relative(k@h,v@w),loaded_all=relative(z,tz),loaded_worst=float(np.max(np.linalg.norm(z-tz,axis=1)/np.maximum(1.e-12,np.linalg.norm(tz,axis=1)))),
        min_returned_weight_mode=min(i['minimum_pump_mode_energy_fraction'] for i in ops),
        required_program_pump_teeth=max(n,m),upstream_compiler='classical W-only; no X labels',extra_coherent_hardware=0)


def r25():
    rows=[case(n,m,k,mode) for n,m in ((8,13),(16,16),(24,16),(32,32)) for k in ('dense','complex_dense','spiky')
          for mode in ('raw','hungarian','library','optimized')]
    record(25,parent=24,name='Cost-aware singular-triplet reordering and gauge for native N-way nonlinear refactorization',
      hypothesis='The same dense W admits many SVD programs with identical singular values but very different physical eigenphases, diagonal correction and pump shape returns. Select a representation upstream that minimizes positive pump action and tied-diagonal sensitivity without changing the optical hardware.',
      construction='Jointly permute the singular triplets and rephase U columns and V† rows with conjugate masks. The middle native attenuation bank is assigned the reordered singular values; no extra optical permutation or phase bank is needed because the complete factors are programmed anew. A Hungarian assignment maximizes the combined real traces, then a library and greedy signed swaps/phase changes score positive eigenphase area plus a measured-algebra commutator proxy. Rectangular and complex matrices are supported.',
      falsifier='Assert the reconstituted target from every gauge to 1e−11, and then propagate both independently programmed matrices through the actual loaded N-way Hamiltonian with two symmetric correction substeps. The phase-area/commutator proxy can favor a worse loaded transfer. Compare real electrical pump/stabilization costs, full range bounded inputs and actual complex pump-mode return without fitting any data labels.',
      constraints='Selectively phase-matched N-way device at 25 GHz, conditional Eπ2=1 pJ, 0.4 dB/guide visit and 12-slot recovery, each native gain below 20dB. Raw optical W must be precompiled; fresh matrix compilation and addressing cost unpriced and may dominate at high update rates. The physical architecture retains the same number of layers and spectral controls across representations.',tested=rows)
if __name__=='__main__':r25()
