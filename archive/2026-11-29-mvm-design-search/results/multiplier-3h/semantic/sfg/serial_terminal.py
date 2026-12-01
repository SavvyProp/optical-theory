"""Collect one sorted idler band at a time in a single native DFG accumulator."""
import argparse,json
from math import sqrt
import numpy as np
from scipy.optimize import least_squares
from terminal_dfg import run

def design(l,eta,m,loss,rawdb,inner_db,pumpdb,frac_retrieved=1.,groups=None,normalized_target=None):
    b=int(2*l if groups is None else groups);rh=10**(-loss/20);rr=10**(-rawdb/20);internal=10**(-inner_db/20);pr=10**(-pumpdb/20)
    # Cost variables are the pump angles as launched, once per sorted band.
    total=sum(pr**q for q in range(m));goal=np.full(b,sqrt(eta/b)) if normalized_target is None else sqrt(eta)*np.asarray(normalized_target)
    def coefficients(a):
        out=np.zeros(b);seen=np.zeros(b)
        for j in range(b):
            current=np.zeros(b);current[j]=rr**j*sqrt(frac_retrieved)
            for q in range(m):
                t=a[j]*pr**q;out,current=out*np.cos(t)+current*np.sin(t),current*np.cos(t)-out*np.sin(t)
                if q+1<m:out*=internal;current*=internal
            if j+1<b:out*=rh
        return out
    later=np.cumsum((goal*goal)[::-1])[::-1]-goal*goal
    ana=np.arcsin(np.minimum(1.,goal/np.sqrt(1-later)))/total
    def res(a):return np.r_[coefficients(a)-goal,1e-5*a]
    o=least_squares(res,ana,bounds=(np.zeros(b),np.full(b,np.pi/2/total)),gtol=1e-11)
    return o.x,coefficients(o.x)
def test(n,k,l,db,eta,m,ld,rawdb,inner,pumpdb,bright,seed=261126):
    u,c=design(l,eta,m,ld,rawdb,inner,pumpdb)
    q=run(n,k,l,db,eta,'serial',.8+(m-1)*pumpdb,seed=seed,design=(u,c),port_photons=bright)
    q.update(terminal_raw_bands=2*l,terminal_visits=m*2*l,passes_per_sorted_band=m,native_accumulator_hop_db=ld,
       sorted_input_storage_loss_per_slot_db=rawdb,local_subpass_loss_db=inner,local_pump_subpass_loss_db=pumpdb,
       compute_guides_plus_terminal=k+1,passive_band_delay_paths=2*l,terminal_pump_teeth_per_visit=1,
       reusable_distinct_terminal_frequencies=2*l,code='Exact 2x2 beamsplitter recurrence per spectral position. No ideal concurrent star converter.')
    return q
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--widths',nargs='+',type=int,default=[48,64]);p.add_argument('--lanes',nargs='+',type=int,default=[2,3])
    p.add_argument('--gains',nargs='+',type=float,default=[24,25]);p.add_argument('--etas',nargs='+',type=float,default=[.55,.75,.92]);p.add_argument('--passes',nargs='+',type=int,default=[1,2,3]);p.add_argument('--bright',nargs='+',type=int,default=[60000,100000]);p.add_argument('--loss',type=float,default=.25);p.add_argument('--rawloss',type=float,default=.08)
    s=p.parse_args()
    for n in s.widths:
        for l in s.lanes:
            for g in s.gains:
                for m in s.passes:
                    for eta in s.etas:
                        for b in s.bright:
                            print(json.dumps(test(n,2,l,g,eta,m,s.loss,s.rawloss,.25,.3,b),allow_nan=False),flush=True)
