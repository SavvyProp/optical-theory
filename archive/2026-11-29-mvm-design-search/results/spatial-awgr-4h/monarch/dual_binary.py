"""Two fixed seam paths selected by a nonrepeating balanced word, cost two gates globally."""
import json,math
from collections import defaultdict
import numpy as np
from tile_packet import HERE
from dual_seam import signatures


def main():
    rng=np.random.default_rng(767183);best={};trials=0
    for k in [8,16,4,12]:
        for s in [2,3,4,5]:
            for base in sorted({s*(k-1)+k+i for i in [1,3,5,k//2,k]}|{2*k+3,3*k+1}):
                if 2*(base+s*(k-1))*25>6500:continue
                sig=signatures(k,s,base,0);mn=max(map(len,sig));f=np.r_[np.arange(k),base+s*np.arange(k)]
                width=max(f)-min(f)+1;grp=defaultdict(list)
                for v in sig:grp[len(v)].append(v)
                batch={le:np.array(v) for le,v in grp.items()};count={le:np.array([sig[tuple(v)] for v in vals]) for le,vals in batch.items()}
                for L in range(mn,2*k+1):
                    if L%2 or L not in [mn,mn+1,mn+2,2*k-2]:continue
                    for _ in range(80):
                        trials+=1;word=rng.permutation(np.r_[np.full(L//2,-1),np.ones(L//2,dtype=int)]);a=rng.choice([.125,.25,.375,.50,.625]);t=np.r_[0,np.cumsum(1+a*word)[:-1]]/L
                        moments=np.exp(2j*np.pi*np.arange(-width,width+1)[:,None]*t).sum(axis=1)/L;worst=1.;wgt=0.;entries=0
                        for le,inds in sorted(batch.items(),reverse=True):
                            mats=moments[inds[:,:,None]-inds[:,None,:]+width];eig=np.linalg.eigvalsh(mats);low=eig[:,0].min()
                            if low<.0005:worst=1e8;break
                            worst=max(worst,np.max(np.sqrt(eig[:,-1]/eig[:,0])));wgt+=np.sum((1/eig).sum(axis=1)*count[le]);entries+=le*np.sum(count[le])
                        if worst>50:continue
                        inv=wgt/entries;score=inv+.01*worst+.0003*max(f);key=(k,L);row=dict(k=k,replica_stride=s,replica_offset=base,phase_visits=L,den=L,dual_guard=0,
                            alternating_seam_fraction=float(a),seam_word=word.tolist(),condition_max=float(worst),mean_inverse_power_penalty=float(inv),pump_span_bins=int(2*max(f)),retained_leakage_constraints=mn)
                        if key not in best or score<best[key][0]:best[key]=(score,row)
            (HERE/'dual-binary-front.json').write_text(json.dumps(dict(trials=trials,seed=767183,viable=[v[1] for v in best.values()]),indent=1))
if __name__=='__main__':main()
