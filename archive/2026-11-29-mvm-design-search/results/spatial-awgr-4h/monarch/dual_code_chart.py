"""Native redundant-quadrature comb chart with both replicas emitted and accepted.

Each rail physically carries z_j at f_j and its conjugate at g_j. A general
real operator on 2K real values requires complex entries on both spectral
lobes. The fixed Fourier delay changes by T/den between traversals, giving
independent equations for colliding sum-frequency addresses. No nonlinear
conjugator is required at a boundary between two of these native devices.
"""
import json,math
import numpy as np
from tile_packet import HERE

def inventory(k,s,base,L,den,g=0):
    F=np.r_[np.arange(k),base+s*np.arange(k)];sums=np.unique(F[:,None]+F)
    allowed=np.r_[np.arange(-g,k+g),np.arange(base-g,base+s*(k-1)+g+1)]
    inside=set(F.tolist());retain=set(allowed.tolist());D=0;worst=1.;aliases=fail=0
    for u in sums:
        f=np.array([v for v in F if u-v in retain]);sel=np.array([u-v in inside for v in f]);A=np.exp(2j*np.pi*f[:,None]*np.arange(L)/den);D=max(D,len(f))
        if len(f)==0:continue
        if len(np.unique(f%den))<len(f):aliases+=1
        sing=np.linalg.svd(A,compute_uv=False);P=A@np.linalg.pinv(A,rcond=1e-8)
        err=np.max(abs((P-np.eye(len(f)))[:,sel])) if np.any(sel) else 0.
        fail+=int(err>1e-7);worst=max(worst,(sing[0]/sing[-1]) if sing[-1]>1e-9 else 1.e15)
    return dict(K=k,s=s,base=base,L=L,den=den,guard=g,distinct_native=2*k,native_span=int(max(F)),pump_slots=int(2*max(F)+1),active_weight_addresses=len(sums),
        max_simultaneous_equations=D,clashing_addresses=aliases,unsupported_pumps=fail,worst_condition=worst)
def main():
    out=[];total=0
    for k in [4,6,8,12,16,24]:
        for s in [1,2,3,4,5]:
            best={}
            for base in [k+2,2*k+1,2*k+3,s*(k-1)+2*k+1]:
                F=np.r_[np.arange(k),base+s*np.arange(k)]
                if max(F)*50>6500 or 2*max(F)+1>516:continue
                for g in [0,1]:
                    for L in sorted(set([k,k+1,k+2,k+(k+1)//2,2*k])):
                        for den in sorted(set([L,L+1,L+2,2*k+1,2*k+3])): 
                            if den<L:continue
                            total+=1;r=inventory(k,s,base,L,den,g)
                            if r['unsupported_pumps']==0:
                                key=(L,g);prior=best.get(key)
                                if prior is None or r['worst_condition']*(1+.001*2*max(F))<prior[0]:best[key]=(r['worst_condition']*(1+.001*2*max(F)),r)
            out.extend(v[1] for v in best.values())
        (HERE/'dual-code-charts.json').write_text(json.dumps(dict(trials=total,viable=out),indent=1))
if __name__=='__main__':main()
