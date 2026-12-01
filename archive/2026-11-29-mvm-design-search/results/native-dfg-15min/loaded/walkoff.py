"""Flat-vs-sloped phase matching and exact first-order (low native amplitude) compiler price.
The matrix response H[k,j] comes from integrating the traveling interaction across the
guide with group-velocity mismatch. This does not integrate the strongly loaded case.
"""
from pathlib import Path
import json
import numpy as np
from study import HERE,N,Stage
def get(n,Nbranch,delta_p,delta_i,seed,db=29.,br=130000,up=8):
    r=np.random.default_rng(np.random.SeedSequence([seed,N]));w=r.normal(size=(2,n,n));w/=np.linalg.norm(w,axis=2,keepdims=True)
    k,j=np.indices((n,n))
    mismatch=((j+k-(n-1))*delta_p-(k-(n-1)/2)*delta_i)*.025
    H=np.sinc(mismatch)
    ix=np.unravel_index(np.argmin(abs(H)),H.shape)
    bounds=list(map(float,[np.min(H),np.max(H)]))
    def pwr(z):
      g=Nbranch;h=n//g
      anti=np.zeros((2*n-1,n),complex);anti[k+j,j]=z
      masks=np.fft.ifft(anti,axis=1).T
      # Same schema as the finite-guard core; use flat compile vs conditional
      # pre-emphasis, with no extra monitor or external gain.
      order=np.arange(n).reshape(g,h)[:,::-1];src=masks[order]
      scale=(g/np.sqrt(10**(db/10))*10**(((.4+.06)*np.arange(h)+(.5+.06)*(h-1-np.arange(h)))/20))
      return np.sum(abs(src*scale[None,:,None])**2)
    singular=bool(abs(H[ix])<1e-10)
    ratios=None if singular else [float(pwr(v/H)/pwr(v)) for v in w]
    return dict(branches=Nbranch,seed=seed,pump_minus_signal_walk_ps=delta_p,idler_minus_signal_walk_ps=delta_i,
                transfer_minmax=bounds,min_abs=float(abs(H[ix])),near_null_count=int(np.sum(abs(H)<.1)),
                weak_cost_ratio=ratios,exact_zero_count=int(np.sum(abs(H)<1e-10)),example_worst_pair=list(map(int,ix)))
if __name__=='__main__':
 rows=[]
 for b in [2,4,8]:
  for seed in [101,36117]:
   for ti in (0.,.1,.25,.5,1.):
    for tp in (0.,.1,.2,.3,.4,.5,.6,.64,.75,.8,1.,1.25,1.5,2.,3.,4.):
     rows.append(get(N,b,tp,ti,seed))
 (HERE/'phase-matching.json').write_text(json.dumps(rows)+'\n')
 for row in rows:
  if row['branches']==4 and row['seed']==101 and row['idler_minus_signal_walk_ps']==0. and row['pump_minus_signal_walk_ps'] in (0,.2,.3,.4,.5,.6,.64,.75,1,2):
   print(row['pump_minus_signal_walk_ps'],row['min_abs'],row['weak_cost_ratio'],row['exact_zero_count'])
