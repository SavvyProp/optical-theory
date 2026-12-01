"""Exact cyclic shuffles using pairwise-coprime physical routers of at most eight ports.

Each optical amplitude encounters one device per digit. The final selected
coarse bus allows the mux and distributor to use pruned trees. All active fine
sorter inputs and outputs are independent, so it needs full banks instead.
"""
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations, permutations, product
from math import comb, gcd, prod
from pathlib import Path
import csv
import numpy as np
from routed_compiler import Fabric, SpectralRouter, geometry


@dataclass(frozen=True)
class CRTRouter:
    stages: tuple

    def __post_init__(self):
        r=self.radices
        if not r or any(not 2 <= x <= 8 for x in r) or any(gcd(a,b)>1 for a,b in combinations(r,2)):
            raise ValueError('Each digit must use a pairwise-coprime radix from two through eight.')

    @property
    def radices(self):return tuple(s.m for s in self.stages)

    @property
    def m(self):return prod(self.radices)

    @property
    def flat(self):return all(s.flat for s in self.stages)

    def cyclic(self,frequency):
        frequency=np.asarray(frequency)
        ports=np.arange(self.m)
        out=1.
        for stage in self.stages:
            out=out*stage.cyclic(frequency)[ports%stage.m]
        return out


def digit_order(m,radices,first):
    """Wire labels left to right at the output of a bank working digit first."""
    digits=[i for i in range(len(radices)) if i!=first]+[first]
    return sorted(range(m),key=lambda n:tuple(n%radices[i] for i in digits))


def layout(radices):
    """Fixed direct-wire transpose when all left/right macros are bank ordered.

    Reordering ports between trees is cost-free only if the user can label the
    external ports accordingly. Report any unsynthesized exterior permutations.
    """
    r=tuple(radices);m=prod(r)
    tree=tuple(sorted(r))
    tree_counts=[prod(tree[:i]) for i in range(len(r))]
    full_counts=[m//x for x in r]
    layout_orders=[digit_order(m,r,i) for i in range(len(r))]
    per_path=np.zeros(m,int);total=0
    for current,nxt in zip(layout_orders,layout_orders[1:]):
        ranks={x:i for i,x in enumerate(nxt)}
        for i,left in enumerate(current):
            for right in current[i+1:]:
                if ranks[left]>ranks[right]:
                    total+=1;per_path[left]+=1;per_path[right]+=1
    return dict(radices='x'.join(map(str,r)),m=m,native_n=m*m,
                fine_bank_counts=full_counts,fine_bank_radices=r,
                coarse_tree_counts=tree_counts,coarse_tree_radices=tree,
                total_fine_sorter_devices=sum(full_counts),
                coarse_mux_devices=sum(tree_counts),coarse_demux_devices=sum(tree_counts),
                total_router_devices=sum(full_counts)+2*sum(tree_counts),
                router_traversals_per_input_output_path=3*len(r),
                fine_router_traversals=len(r),coarse_router_traversals=2*len(r),
                interbank_waveguides=m*max(0,len(r)-1),direct_planar_crossing_sites=total,
                crossing_count_mean_per_wire=float(np.mean(per_path)),
                crossing_count_max_per_wire=int(max(per_path)),crossing_count_by_wire=per_path.tolist(),
                fine_fir_aperture_periods=sum(1-1/x for x in r),
                terminal_bare_fir_aperture_coarse_periods=2*sum(1-1/x for x in r),
                coarse_equalizer_rings=sum(n*(x-1) for n,x in zip(tree_counts,tree)),
                fine_combined_passivity_case='identical passive bank devices per digit',
                external_permutation='absorbed into optical guide labels; exterior placement unverified')


def radices_for(max_m):
    valid=[]
    for count in range(1,5):
        for r in combinations(range(2,9),count):
            if prod(r)<=max_m and all(gcd(a,b)==1 for a,b in combinations(r,2)):
                valid.append(r)
    return sorted(valid,key=lambda r:(prod(r),len(r)))


def make_fabric(radices,stride,*,native='local',flat=True,order=1,fine_db=0.,coarse_db=0.):
    fine=CRTRouter(tuple(SpectralRouter(r,loss_db=fine_db) for r in radices))
    mux=CRTRouter(tuple(SpectralRouter(r,loss_db=coarse_db) for r in radices))
    demux=CRTRouter(tuple(SpectralRouter(r,loss_db=coarse_db,flat=flat,order=order) for r in radices))
    return Fabric(stride,fine,mux,demux,native)


def compile_batched(w,fab,*,batch=8):
    """Memory bounded calibrated coefficients with independent true routing residuals.

    Exploit exact B-unitarity up to a global loss scalar when fine calibrated
    modes are orthogonal and there are no differential router losses. Fall back
    to full solve whenever a batch fails the Gram check. This is independently
    verified on the complete native basis plus exterior bus modes.
    """
    m=fab.m;f,u,r,native,rows=fab.assignment() if hasattr(fab,'assignment') else geometry(m,fab.stride)
    v=fab.output_map(f)
    proj=v[np.repeat(np.arange(m),m),np.arange(m*m)] if fab.native=='local' else np.linalg.norm(v,axis=0)
    gin=fab.inlet_map(f).T.conj();conj=gin.conj();n=m*m
    all_h=[];max_gram=err2=ext2=0.
    for part in range(0,len(u),batch):
        ix=slice(part,part+batch)
        em=fab.mux_map(r[ix]).transpose(1,2,0)
        b=(em[:,:,:,None]*gin[None,:,None,:]).reshape(-1,n,n)
        target=np.where(native[ix],w[rows[ix],np.arange(n)[None,:]]/proj[rows[ix]],0.)
        # Spatial indices have no repeated nonlinear mixing factor when ideal.
        # A scalar normalization keeps common insertion loss explicit.
        magnitude=np.sum(abs(b)**2,axis=(1,2))/n
        gram=b@b.conj().swapaxes(1,2)
        gramerr=np.linalg.norm(gram/magnitude[:,None,None]-np.eye(n),axis=(1,2))/np.sqrt(n)
        max_gram=max(max_gram,float(max(gramerr)))
        if max(gramerr)<1e-9:
            h=(b.conj().swapaxes(1,2)@target[:,:,None])[:,:,0]/magnitude[:,None]
        else:
            h=np.linalg.solve(b,target[:,:,None])[:,:,0]
        bus=(b@h[:,:,None])[:,:,0]
        err2+=np.linalg.norm(bus-target)**2
        ext2+=np.linalg.norm(bus[~native[ix]])**2
        all_h.append(h.reshape(-1,m,m))
    h=np.concatenate(all_h)
    return u,h,dict(max_gram=max_gram,bus_residual=float(np.sqrt(err2)/np.linalg.norm(w)),
                    outside_squared_fraction=float(ext2/np.linalg.norm(w)**2),
                    pump_norm=float(np.linalg.norm(h)**2/np.linalg.norm(w)**2))


def test():
    rgen=np.random.default_rng(741);results=[]
    for rad in radices_for(24):
        m=prod(rad);s=m+1
        fab=make_fabric(rad,s)
        co=fab.inlet.cyclic(np.arange(m))
        np.testing.assert_allclose(co,np.eye(m),atol=2e-13)
        off=fab.inlet.cyclic(np.linspace(-.51,m+.3,51));np.testing.assert_allclose(np.sum(abs(off)**2,axis=0),1,atol=2e-13)
        budget=layout(rad)
        if len(rad)==2:
            assert budget['direct_planar_crossing_sites']==comb(rad[0],2)*comb(rad[1],2)
        if m<=15:
            n=m*m;w=rgen.normal(size=(n,n));w/=np.linalg.norm(w,axis=1,keepdims=True)
            u,h,res=compile_batched(w,fab,batch=4)
            v=fab.output_map(geometry(m,s)[0]);desired=v[np.repeat(np.arange(m),m),np.arange(n)]
            err=np.sqrt(np.sum((1/abs(desired)**2-1)*np.sum(w**2,axis=1))/np.linalg.norm(w)**2)
            assert res['bus_residual']<1e-11
            results.append(dict(m=m,radices=rad,stride=s,pump_teeth=int(u[-1]-u[0]+1),
                                max_active_per_visit=int(np.max((abs(h)>1e-9).sum(axis=0))),
                                local_rms=err,**res))
    d=Path(__file__).resolve().parent
    import json
    (d/'hierarchy-checks.json').write_text(json.dumps(results,indent=2)+'\n')
    ledgers=[layout(rad) for rad in radices_for(280)]
    with (d/'hierarchy-ledger.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,ledgers[0].keys());writer.writeheader();writer.writerows(ledgers)
    print(len(results),'all-basis and',len(ledgers),'CRT inventory cases')


if __name__=='__main__':test()
