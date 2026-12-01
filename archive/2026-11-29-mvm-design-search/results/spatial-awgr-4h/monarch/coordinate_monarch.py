"""Identity-first, rank-complete Monarch using fixed optical routing and column selection."""
import json
import numpy as np
from tile_packet import HERE,make_w


def verify(m,k,staggered,seed):
    n=m*k;w=make_w(np.random.default_rng(seed),n,'dense');p=np.repeat(np.arange(m),k);j=np.tile(np.arange(k),m)
    # Native group delivered by one fixed AWGR. Rotating the groups changes
    # which ownership rail sees a surviving coordinate at a given time.
    group=(j if staggered else p+j)%m
    y=np.zeros((m,k,n));ranks=[];seen=np.zeros((m,n),int)
    for t in range(m):
        for q in range(m):
            src=np.flatnonzero((group+t)%m==q);seen[q,src]+=1
            if len(src)!=k:raise AssertionError('Unbalanced local bank')
            B=w[q*k:(q+1)*k,src]
            y[q]+=B@np.eye(n)[src]
            for a in range(m):ranks.append(np.sum(p[src]==a))
    assert np.all(seen==1)
    return dict(m=m,k=k,N=n,port='staggered' if staggered else 'common',degrees_per_block_per_term=int(max(ranks)),
                exact_terms=m,first_bank_programmable_coefficients=0,second_bank_distinct_weights=m*m*k*k,
                calls_to_arbitrary_local_k_by_k_engine=m*m,final_basis_rms=float(np.linalg.norm(y.reshape(n,n)-w)/np.linalg.norm(w)),
                local_engine='one-shot only when each enabled input-output sum address is independently writable; otherwise needs phase-resolved repeats')
if __name__=='__main__':
    rows=[verify(m,k,s,832451) for m,k in [(2,32),(4,16),(8,8),(8,16),(10,10),(12,12)] for s in [True,False]]
    (HERE/'coordinate-monarch.json').write_text(json.dumps(rows,indent=1))
