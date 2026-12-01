"""Universal rank-compensated Monarch on M spatial ports with K WDM carriers per port.

A cyclic physical AWGR allocates K/M channels for every source/destination pair.
Each term can carry that many singular modes of each KxK block. M terms close
all native basis columns regardless of block rank. Bounds grant ideal local banks.
"""
import json
import numpy as np
from monarch_controls import bounds
from tile_packet import HERE,make_w


def prepare(w,m,k):
    n=m*k;r=k//m;assert k%m==0
    a=np.zeros((m,m,k,k));b=np.zeros_like(a)
    for q in range(m):
        for p in range(m):
            u,d,vh=np.linalg.svd(w[q*k:(q+1)*k,p*k:(p+1)*k],full_matrices=False)
            slots=np.arange((q-p)%m,k,m)
            for j in range(m):
                terms=np.arange(j*r,(j+1)*r)
                a[j,p,slots,:]=np.sqrt(d[terms])[:,None]*vh[terms]
                b[j,q][:,slots]=u[:,terms]*np.sqrt(d[terms])[None,:]
    result=np.zeros_like(w);x=np.eye(n).reshape(m,k,n);errs=[]
    p,t=np.indices((m,k));q=(p+t)%m
    for A,B in zip(a,b):
        mid=A@x;sw=np.empty_like(mid);sw[q,t]=mid;result+=(B@sw).reshape(n,n)
        errs.append(float(np.linalg.norm(result-w)/np.linalg.norm(w)))
    return a,b,errs


def main():
    out=[]
    for m,k in [(2,8),(2,16),(2,32),(2,64),(4,8),(4,16),(4,32),(4,64),(8,8),(8,16),(8,32),(8,64)]:
        for seed in [923884,280134]:
            w=make_w(np.random.default_rng(seed),m*k,'dense');a,b,er=prepare(w,m,k)
            tests={}
            for sl in [.008,.032]:
                for nf in [1.,2.3]:
                    tests[f'{sl} {nf}']=bounds(w,a,b,slope=sl,nsp=nf,reads=96,mid_db=1.8)
            out.append(dict(seed=seed,m=m,k=k,N=k*m,physical_AWGR_radix=m,native_teeth_per_rail=k,
                            independent_wavelength_routes_per_pair=k//m,required_terms=m,local_engine_weights=k*k,
                            ideal_dense_pump_teeth_if_one_shot=k*k,within_516_if_one_shot=k*k<=516,
                            target_basis_error_after_each_term=er,modal_optimistic=tests))
    (HERE/'rectangular-monarch.json').write_text(json.dumps(out,indent=1))
if __name__=='__main__':main()
