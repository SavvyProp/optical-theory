"""Spectrum of the exact weak-field program-to-matrix map for each finite layout."""
import argparse,json
from math import sqrt
import numpy as np
from detuned_loops import drive,train as dtrain
from partial_guard import train as gtrain
from wrapped_sfg import prepare

def example(n,k,kind,seed,guard):
    s=4.;g=100.;up=8;eye=np.eye(n);order=n*n
    def op(w):
        if kind=='guard':
            p=prepare(w,k,s,g,0.)
            return gtrain(p,eye,s,g,up,guard,'weak')[0].T.ravel()
        p=drive(w,k,s,g)
        return dtrain(p,eye,s,g,up,'weak')[0].T.ravel()
    j=np.zeros((order,order),complex)
    for q in range(order):
        w=np.zeros((n,n));w.ravel()[q]=1;j[:,q]=op(w)
    rng=np.random.default_rng(seed);w=rng.normal(size=(n,n));w/=np.linalg.norm(w,axis=1,keepdims=True)
    u,e,vh=np.linalg.svd(j,full_matrices=False);tar=w.ravel();weights=u.conj().T@tar
    norms=[];res=[]
    for cutoff in [1e-9,1e-4,.01,.05,.1]:
        ok=e>=cutoff
        p=vh[ok].conj().T @ (weights[ok]/e[ok])
        norms.append(np.linalg.norm(p)/np.linalg.norm(tar));res.append(np.linalg.norm(j@p-tar)/np.linalg.norm(tar))
    return dict(width=n,branches=k,layout=kind,guard_slices=guard,rank=int(np.sum(e>1e-9)),unknowns=order,e_min=e[-1],e_median=np.median(e),e_max=e[0],separate_full_rank=e[-1]>1e-9,weak_identity_rms=np.linalg.norm(j-np.eye(order))/sqrt(order),svd_cutoff=[1e-9,1e-4,.01,.05,.1],relative_weak_ls_residual=res,program_l2_ratio_to_nominal=norms)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--widths',nargs='+',type=int,default=[8,12,16,24]);a.add_argument('--branches',nargs='+',type=int,default=[2,4]);z=a.parse_args()
    for n in z.widths:
        for k in z.branches:
            for mode,h in [('detuned',0),('guard',0),('guard',(int(np.ceil(n/k))-1)//2),('guard',int(np.ceil(n/k))-1)]:
                print(json.dumps(example(n,k,mode,261126,h),allow_nan=False,default=lambda x:x.item()),flush=True)
