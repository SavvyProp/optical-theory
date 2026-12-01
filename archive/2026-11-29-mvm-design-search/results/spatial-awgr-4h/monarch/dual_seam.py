"""Search one alternating two-path seam against fixed delays for redundant native charts."""
import datetime,json,math
import numpy as np
from tile_packet import HERE

def signatures(k,s,base,g):
    f=np.r_[np.arange(k),base+s*np.arange(k)];native=set(f);ret=set(np.r_[np.arange(-g,k+g),np.arange(base-g,f[-1]+g+1)]);dist={}
    for u in np.unique((f[:,None]+f).ravel()):
        want=np.array([v for v in f if u-v in ret]);idx=want-want[0]
        tag=tuple(idx);dist[tag]=dist.get(tag,0)+1
    return dist
def main():
    best={};total=0
    for k in [8,16,4,6,12,24]:
        for s in [1,2,3,4,5]:
            for base in np.unique(np.r_[k+np.arange(2,7),2*k+np.arange(0,min(k,5)),s*(k-1)+k+np.arange(0,4),3*k]):
                base=int(base)
                if 2*(base+s*(k-1))*25>6500:continue
                for guard in [0,1]:
                    sig=signatures(k,s,base,guard);mn=max(map(len,sig))
                    for L in range(mn,2*k+1):
                        if L not in [mn,mn+1,2*k-2,2*k]:continue
                        for jitter in [0,.125,.250,.375,.500,.625,.75]:
                            total+=1;ts=(np.arange(L)+(np.arange(L)%2)*jitter)/L
                            if L%2 and jitter:continue
                            cond=0.;scatter=0.;num=0
                            for v,ct in sig.items():
                                A=np.exp(2j*np.pi*np.array(v)[:,None]*ts);sv=np.linalg.svd(A,compute_uv=False)
                                if sv[-1]<1e-7:cond=1e10;break
                                cond=max(cond,sv[0]/sv[-1]);scatter+=ct*L*np.sum(1/sv**2);num+=ct*len(v)
                            if cond>50:continue
                            inv=scatter/num;tag=(k,L,guard);sc=inv+cond*.01+2*(base+s*(k-1))*.0004
                            row=dict(k=k,replica_stride=s,replica_offset=base,phase_visits=L,den=L,dual_guard=guard,alternating_seam_fraction=jitter,
                                condition_max=float(cond),mean_inverse_power_penalty=float(inv),pump_span_bins=2*(base+s*(k-1)),retained_leakage_constraints=mn)
                            if tag not in best or sc<best[tag][0]:best[tag]=(sc,row)
        (HERE/'dual-seam-front.json').write_text(json.dumps(dict(trials=total,viable=[x[1] for x in best.values()]),indent=1))
if __name__=='__main__':main()
