"""Finite-extinction native-data projection between weak, shared-pump DFG visits."""
import argparse,json
from math import pi,sqrt
import numpy as np
from scipy.optimize import least_squares
from terminal_dfg import run

def invariant_bound(b):
    # For any passive, translation-invariant linear frequency converter on the
    # coarse grid, each Fourier sector has transfer magnitude at most 1.
    th=(np.arange(16384)+.5)*2*pi/16384
    bright=abs(np.sin(b*th/2)/np.sin(th/2))/sqrt(b)
    return float(np.mean(bright)**2)

def filtered_weights(l,eta,passes,ld,li,lp,extinction,stop_idler=True):
    b=2*l;m=128
    ds,isur,psur=10**(-np.array([ld,li,lp])/20)
    rejection=10**(-extinction/20)
    valid_d=np.full(m,rejection);valid_d[0]=1
    valid_i=np.full(m,rejection if stop_idler else 1.);valid_i[:b]=1.
    order=np.arange(m);inputs=np.exp(2j*pi*np.outer(np.arange(b),order)/m)
    summed=sum(psur**j for j in range(passes))
    desired=np.arcsin(sqrt(eta));launched=desired/summed
    def kernel(q):
        p=np.fft.ifft(q,n=m)*m;c=inputs.copy();d=np.zeros_like(c)
        for j in range(passes):
            a=p*psur**j;t=abs(a);co=np.cos(t);v=a*np.sinc(t/pi)
            d,c=co*d+v.conj()*c,co*c-v*d
            if j+1<passes:
                d=np.fft.ifft(np.fft.fft(d,axis=1)*valid_d,axis=1)*ds
                c=np.fft.ifft(np.fft.fft(c,axis=1)*valid_i,axis=1)*isur
        return np.mean(d,axis=1).real
    target=np.full(b,sqrt(eta/b))
    def fun(q):return np.r_[kernel(q)-target,3e-6*q]
    initial=np.full(b,launched/sqrt(b));best=None
    for z in [.65,1,1.7]:
        r=least_squares(fun,z*initial,max_nfev=70,gtol=1e-8)
        if best is None or np.linalg.norm(r.fun)<np.linalg.norm(best.fun):best=r
    return best.x,kernel(best.x)

def test(n,k,l,db,eta,m,ld,li,lp,ext,bright,seed=261126):
    u,c=filtered_weights(l,eta,m,ld,li,lp,ext)
    q=run(n,k,l,db,eta,'filtered',.8+lp*(m-1),seed=seed,design=(u,c),port_photons=bright)
    q.update(terminal_visits=m,native_passband_hop_db=ld,kept_idler_hop_db=li,pump_hop_db=lp,
             adjacent_data_group_extinction_db=ext,stationary_unrestricted_coherent_transfer_upper_bound=invariant_bound(2*l),
             terminal_external_return_db=.8,projection_filters_per_terminal_bank=2,
             net_compute_plus_terminal_guides=k+1,seed=seed)
    return q
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=48);p.add_argument('--lanes',type=int,default=3);p.add_argument('--branches',type=int,default=2)
    p.add_argument('--gains',type=float,nargs='+',default=[24,25,26]);p.add_argument('--targets',type=float,nargs='+',default=[.65,.85])
    p.add_argument('--passes',type=int,nargs='+',default=[2,4,6,8]);p.add_argument('--exts',type=float,nargs='+',default=[10.,25.]);p.add_argument('--brights',type=int,nargs='+',default=[60000,90000,140000])
    p.add_argument('--d',type=float,default=.4);p.add_argument('--i',type=float,default=.5);p.add_argument('--p',type=float,default=.3);z=p.parse_args()
    for m in z.passes:
        for ext in z.exts:
            for g in z.gains:
                for eta in z.targets:
                    conv=filtered_weights(z.lanes,eta,m,z.d,z.i,z.p,ext)
                    for b in z.brights:
                        q=run(z.width,z.branches,z.lanes,g,eta,'filtered',.8+z.p*(m-1),design=conv,port_photons=b)
                        q.update(terminal_visits=m,native_passband_hop_db=z.d,kept_idler_hop_db=z.i,pump_hop_db=z.p,adjacent_data_group_extinction_db=ext,
                                 stationary_unrestricted_coherent_transfer_upper_bound=invariant_bound(2*z.lanes),terminal_external_return_db=.8)
                        print(json.dumps(q,allow_nan=False),flush=True)
