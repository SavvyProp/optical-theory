"""Fixed source address pruning while retaining arbitrary two-column graph maps."""
from math import ceil,sqrt
from functools import lru_cache
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from qnd_forest import index_groups,codes
from bs_modes import record,relative
from bs_blocks import matrices


def paths(m,group):
    adj={};edges=[]
    for j in group:
        for r in range(1,m+1):
            u,v=r-j,-r-j;eid=len(edges);edges.append((r-1,j));adj.setdefault(u,[]).append((v,eid));adj.setdefault(v,[]).append((u,eid))
    out=[];used=set()
    for vtx in sorted(adj):
        if vtx in used:continue
        todo=[vtx];used.add(vtx);nodes=[]
        while todo:
            v=todo.pop();nodes.append(v)
            for u,_ in adj[v]:
                if u not in used:used.add(u);todo.append(u)
        out.append(nodes)
    return adj,edges,out


@lru_cache(32)
def prune(n,m,policy):
    groups=index_groups(n,'far');parts=[paths(m,g) for g in groups];U=sorted(set(v for a,e,ps in parts for v in a));lookup={v:i for i,v in enumerate(U)};rows=[]
    for a,e,ps in parts:
        for vs in ps:rows.append(tuple(sorted(lookup[v] for v in vs)))
    rows=sorted(set(rows));ri=[];ci=[]
    for i,nn in enumerate(rows):ri.extend([i]*len(nn));ci.extend(nn)
    M=coo_matrix((np.ones(len(ri)),(ri,ci)),shape=(len(rows),len(U))).tocsc();res=milp(-np.ones(len(U)),integrality=np.ones(len(U)),bounds=Bounds(0,1),constraints=LinearConstraint(M,-np.inf,1),options={'time_limit':12.0,'mip_rel_gap':.02})
    removed=set(U[i] for i in np.flatnonzero(res.x>.5));assert all(len(removed.intersection(vs))<=1 for _,_,ps in parts for vs in ps)
    if policy=='full':removed=set()
    return groups,parts,U,removed,float(-res.mip_dual_bound),bool(res.success)


def fit(w,policy):
    m,n=w.shape;groups,ps,ut,removed,upper,cert=prune(n,m,policy);rem=set(removed);U=sorted(set(ut)-rem);physical={d:i for i,d in enumerate(U)};spec=np.zeros((len(groups),len(U)));basis=np.zeros_like(w);rootcount=0
    for k,(adj,edge,components) in enumerate(ps):
        co={}
        for vs in components:
            chosen=next((v for v in vs if v in rem),None);root=vs[0] if chosen is None else chosen;todo=[root];s={root:1};b={root:0.}
            while todo:
                v=todo.pop()
                for u,e in adj[v]:
                    if u not in s:s[u]=-s[v];b[u]=w[edge[e]]-b[v];todo.append(u)
            t=-sum(s[v]*b[v] for v in vs)/len(vs) if chosen is None else 0.;rootcount+=int(chosen is not None)
            for v in vs:
                co[v]=s[v]*t+b[v]
                if v in physical:spec[k,physical[v]]=co[v]
                else:assert abs(co[v])<1e-12
        for j in groups[k]:
            for i in range(m):basis[i,j]=co[i+1-j]+co[-i-1-j]
    C=codes(len(groups),'walsh');physical_spec=np.linalg.pinv(C.T)@spec;err=relative(basis,w);assert err<1e-11
    return dict(m=m,n=n,policy=policy,addresses_per_band=len(U),shaped_address_count_two_bands=2*len(U),original_addresses_per_band=len(ut),
       omitted=sorted(rem),maximum_omission_upper_bound=upper,exact_max_omission_certified=bool(abs(upper-len(rem))<1e-8) if policy!='full' else False,
       min_remaining_address=min(U),max_remaining_address=max(U),physical_span_single_control_thz=(max(U)-min(U))*.025,
       firstorder_both_signs_read_span_thz=2*max(abs(min(U)),abs(max(U)+n-1))*.025,fixed_root_components=rootcount,
       basis_error=err,summed_written_mask_energy=float(np.sum(physical_spec**2)),max_per_mask_energy=float(np.max(np.sum(physical_spec**2,axis=1))),
       fixed_programs_per_exact_matrix=len(C),holdout_matched_code='one preselected geometry shared across every W and every subsequent X')


def main():
    out=[]
    for n,m in ((8,8),(16,16),(23,31),(32,32),(48,48),(64,64),(64,32),(32,64),(96,64)):
        for policy in ('prune','full'):
            row=[]
            for sd in (831,1279,1871,2131,5521):
                w,_=matrices(n,m,sd);w=w.real;row.append(fit(w,policy))
            out.append(dict(geometry=row[0],five_independent_energy=[r['summed_written_mask_energy'] for r in row],basis_err=max(r['basis_error'] for r in row)))
    record(52,parent=43,name='Fixed comb-tooth pruning for the two-column full-Hankel mirror construction through common graph roots',
      construction='Each paired-column component in 043 is a path, so its pump vertices have exactly one additive alternating free constant. For ANY desired weights, any one selected vertex in that path can be set to zero and all edges are still fitted exactly. Find a single W-independent set of physically omitted pump frequencies d that has at most one vertex in every path of every paired input group. Solve a binary packing problem with one row per path; report the incumbent and dual upper bound, checking every omitted set directly. Fix each chosen path root at zero, use the minimum-energy solution in every unconstrained component, and reconstruct every matrix entry. Both conjugate optical pump bands omit the corresponding physical addresses for the whole run.',
      hypothesis='The earlier 384-shaped-tooth count at N64 includes arbitrary graph-root freedom. Exploiting it globally might lower the source ceiling without changing core visits, physical carrier or ratio of useful nonlinear terms. Pruning controls can also force more pump power into remaining teeth and can leave physical spectral span unchanged.',
      falsifier='Verify all pair components against an identical W-independent omission mask, arbitrary rectangular/square basis reconstruction at five independently drawn W seeds, occupied tooth count across BOTH physical pump bands and remaining frequency span. Compare total optical mask power after temporal Walsh compilation at the same small-signal normalization; reduced source count alone does not imply better energy.',
      constraints='Geometry theorem and finite programs only. Timed MILP bounds are not treated as exact optima unless the reported integer upper and achieved value coincide. The remaining nonlinear-loading/coupling, gain and native readout/weight generation costs are inherited from 038–043. A sparse fixed AWG or filtered control source still needs physical implementation. Source union counts shaped frequencies only; fixed read/mirror controls are additional.',tested=out)
if __name__=='__main__':main()
