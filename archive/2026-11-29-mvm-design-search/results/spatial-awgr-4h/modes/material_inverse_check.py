"""Check the constrained source/terminal inverse on every basis column and pump aperture."""
import json,numpy as np
from ring import terminal_inverse
from weak import HERE

def run():
    k,fs=16,96;mid=(k-1)/2
    a=terminal_inverse(k,fs,2.,2.,.015,.05)
    b=terminal_inverse(k,fs,2.,2.,.015,.05,(.067,.12,1e-8,0.))
    cut=.2;ms=terminal_inverse(k,fs,2.,2.,.015,.05,(.067,.12,cut,.002))
    forbidden=[];native=[]
    for j in range(k):
        i=np.arange(2*k-1)-j;h=np.sinc((j-mid)*.067+(i-mid)*(.067-.12))
        outside=(i<0)|(i>=k);unavailable=(abs(h)<cut)&outside
        if unavailable.any():forbidden.append(np.max(abs(ms[j][unavailable])))
        native.append(np.linalg.matrix_rank(ms[j,~outside,:]))
    r=dict(k=k,fs=fs,all_apertures=k,all_allowed_full_response_relative_difference=float(np.linalg.norm(a-b)/np.linalg.norm(a)),
        maximum_unsupported_programmed_coefficient=max(map(float,forbidden),default=0.),all_native_ranks=list(map(int,native)),
        removed_exterior_apertures=len(forbidden))
    assert r['removed_exterior_apertures']>0 and all(x==k for x in native)
    assert r['all_allowed_full_response_relative_difference']<2e-5 and r['maximum_unsupported_programmed_coefficient']==0.
    (HERE/'material-inverse-verification.json').write_text(json.dumps(r,indent=1)+'\n')
    return r
if __name__=='__main__':print(run())
