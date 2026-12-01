"""Single returning pump pulse for M coherent visits to the fixed terminal DFG mixer."""
import argparse,json
from math import sqrt,pi
import numpy as np
from scipy.optimize import least_squares
from terminal_dfg import run

def design(lanes,eta,kind,visits,losses):
    ld,li,lp=losses;b=2*lanes
    d_h,i_h,p_h=10**(-np.array([ld,li,lp])/20)
    total=sum(p_h**j for j in range(visits))
    area=np.arcsin(sqrt(eta));q0=np.full(b,area/(sqrt(b)*total))
    def kernel(q):
        if kind=='selective':
            strength=np.linalg.norm(q);p=np.ones(1)*strength
        else:p=np.fft.ifft(q,n=2048)*2048
        d=np.zeros_like(p);c=np.ones_like(p)
        for j in range(visits):
            v=p*p_h**j;s=abs(v);b0=v*np.sinc(s/pi);co=np.cos(s)
            d,c=co*d+b0*c,co*c-b0.conj()*d
            if j+1<visits:d*=d_h;c*=i_h
        if kind=='selective':return (d[0]*q/strength).real
        return (np.fft.fft(d)/len(d))[:len(q)].real
    if kind=='selective':return q0,kernel(q0)
    # Match an equal emitted bright state as well as the selective device at
    # identical target angle and losses; unrestricted lattice includes leakage.
    _,target=design(lanes,eta,'selective',visits,losses)
    def fun(q):return np.concatenate((kernel(q)-target,1e-6*q*total))
    best=None
    for s in [.5,1,1.8,3.]:
        v=least_squares(fun,s*q0,max_nfev=100,gtol=1e-10)
        if best is None or np.linalg.norm(v.fun)<np.linalg.norm(best.fun):best=v
    return best.x,kernel(best.x)
def experiment(n,k,l,g,eta,kind,visits,losses,extloss=.8):
    conv=design(l,eta,kind,visits,losses)
    z=run(n,k,l,g,eta,kind,extloss+(visits-1)*losses[2],design=conv)
    z.update(terminal_visits=visits,terminal_data_hop_db=losses[0],terminal_idler_hop_db=losses[1],
             terminal_pump_hop_db=losses[2],terminal_external_return_db=extloss,
             pump_fresh_in_cycle=False,useful_macs=n*n,core_compute_visits=int(np.ceil(n/(k*l)))*k,
             total_nonlinear_guide_count=k+1)
    return z
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--widths',nargs='+',type=int,default=[48,64]);p.add_argument('--lanes',nargs='+',type=int,default=[3])
    p.add_argument('--gains',nargs='+',type=float,default=[23,24,25]);p.add_argument('--etas',nargs='+',type=float,default=[.7,.9,.99])
    p.add_argument('--visits',nargs='+',type=int,default=[2,4,6,8]);p.add_argument('--types',nargs='+',default=['selective','unrestricted'])
    p.add_argument('--dloss',type=float,default=.4);p.add_argument('--iloss',type=float,default=.5);p.add_argument('--ploss',type=float,default=.3);z=p.parse_args()
    for n in z.widths:
        for l in z.lanes:
            for g in z.gains:
                for typ in z.types:
                    for v in z.visits:
                        for eta in z.etas:
                            x=experiment(n,2,l,g,eta,typ,v,[z.dloss,z.iloss,z.ploss])
                            print(json.dumps(x,allow_nan=False),flush=True)
