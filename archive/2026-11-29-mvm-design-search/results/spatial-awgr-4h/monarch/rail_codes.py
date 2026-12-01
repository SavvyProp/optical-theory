"""Exact small-AWGR interval codes for arbitrary contiguous native WDM rails.

Physical port p can carry its K contiguous teeth at any nonnegative offset b_p.
The input AWGR outputs g=(p+b_p+j) mod M. At pump u an independent output
coefficient exists for every active pair (source f, target r=u-f). The largest
number sharing one g,u sets the minimum number of Fourier delay exposures.
"""
from functools import lru_cache
import numpy as np
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix


def inventory(m,k,offsets,wire=None,guard=0):
    w=range(m) if wire is None else wire;F=max(offsets)+2*k-1+2*guard;cnt=np.zeros((m,F),int);groups=np.zeros(m,int)
    for p,b in enumerate(offsets):
        for j in range(k):
            f=b+j;g=(w[p]+f)%m;cnt[g,f:f+k+2*guard]+=1;groups[g]+=1
    return dict(depth=int(cnt.max()),population=groups.tolist(),collision_cells=int(np.sum(cnt>1)),max_pair_sum=int(2*(max(offsets)+k-1)),active_fraction=float(np.mean(cnt>0)))


def solve(m,k,max_base,depth=1,balanced=False,sec=10.,guard=0):
    choices=[(p,b) for p in range(m) for b in range(max_base+1) if p or b==0];U=max_base+2*k-1+2*guard;rows=[];cols=[];val=[]
    nb=m+m*U;lo=[1.]*m+[0.]*(m*U);hi=[1.]*m+[float(depth)]*(m*U)
    if balanced:lo += [float(k)]*m;hi += [float(k)]*m
    for t,(p,b) in enumerate(choices):
        rows.append(p);cols.append(t);val.append(1.)
        for j in range(k):
            f=b+j;g=(p+f)%m
            for r in range(k+2*guard):rows.append(m+g*U+f+r);cols.append(t);val.append(1.)
            if balanced:rows.append(nb+g);cols.append(t);val.append(1.)
    A=coo_matrix((val,(rows,cols)),shape=(len(lo),len(choices))).tocsr();n=len(choices)
    c=np.asarray([b/(n+1) for p,b in choices],float)
    # A feasible MIP incumbent is a constructive certificate independent of
    # whether the integer solver established optimality within the time limit.
    res=milp(c,integrality=np.ones(n),bounds=Bounds(0,1),constraints=[LinearConstraint(A,lo,hi)],options=dict(time_limit=sec,mip_rel_gap=.02))
    if res.x is None:return dict(status=int(res.status),message=res.message,offsets=None,m=m,k=k,max_base=max_base,depth=depth,balanced=balanced,guard=guard)
    chosen=[b for x,(p,b) in zip(res.x,choices) if x>.8];z=inventory(m,k,chosen,guard=guard);assert z['depth']<=depth
    return dict(status=int(res.status),objective=float(res.fun),offsets=chosen,m=m,k=k,max_base=max_base,depth=depth,balanced=balanced,guard=guard,certificate=z)
