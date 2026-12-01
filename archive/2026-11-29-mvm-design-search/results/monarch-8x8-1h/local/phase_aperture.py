"""Two-dimensional phase-matching aperture and passive QPM optimizations.

Delays are total transit time differences across the guide, in ps. Frequencies
are centered independently at the input and output carriers, in THz. All cost
ratios apply to the weight pump rail, before loading, loss and electronics.
"""
import argparse,json
from functools import lru_cache
import numpy as np
from scipy.special import fresnel
from scipy.optimize import minimize_scalar,minimize
from loaded import HERE
C=.299792458 # mm/ps
KUMAR_N=(2.447,2.437,2.281) # pump, signal, idler; calculated for fabricated 4mm chip
N=64

def geometry(label):
    if label=='crt':
        f=np.asarray([i for i in range(72) if i%9!=8])
        return f,f%8,f%9
    h={'contiguous':8,'gap4':12,'gap8':16}[label]
    f=(h*np.arange(8)[:,None]+np.arange(8)).ravel()
    return f,f%h,f//h

def mismatch(label,pitch,tp,ti,center):
    f,_,lane=geometry(label)
    fc=.5*(f.min()+f.max())
    rc=np.full((len(f),1),fc)
    if center=='per-guide':
        for k in np.unique(lane):
            group=lane==k
            rc[group]=.5*(f[group].min()+f[group].max())
    return pitch/1000*(tp*(f[None,:]-fc)+(tp-ti)*(f[:,None]-rc))

def chirped(x,c):
    if abs(c)<1e-9:return np.sinc(x).astype(complex)
    if c<0: return chirped(-np.asarray(x),-c).conj()
    shift=np.asarray(x)/c
    a,b=np.sqrt(2*c)*(shift-.5),np.sqrt(2*c)*(shift+.5)
    sa,ca=fresnel(a);sb,cb=fresnel(b)
    return np.exp(-1j*np.pi*np.asarray(x)**2/c)*((cb-ca)+1j*(sb-sa))/np.sqrt(2*c)

def cost(h,weights=None):
    w=1/np.maximum(abs(h)**2,1e-30)
    return float(np.mean(w)) if weights is None else float(np.average(w,weights=weights))

def summarize(x,H,seed=641):
    rng=np.random.default_rng(seed)
    w=rng.normal(size=(64,64));w/=np.linalg.norm(w,axis=-1,keepdims=True)
    ix=np.unravel_index(np.argmin(abs(H)),H.shape)
    return dict(min_amplitude=float(np.min(abs(H))),off_center_max=float(np.max(abs(x))),
        blind_entries=int(np.sum(abs(H)<1e-8)),below20db_entries=int(np.sum(abs(H)<.1)),
        weakest_row_and_col=list(map(int,ix)),uniform_inverse_power=cost(H),dense_inverse_power=cost(H,w*w),
        phase_free_uncompensated_rms=float(np.sqrt(np.mean(abs(H-1)**2))),
        max_single_entry_inverse_power=float(1/max(abs(H[ix])**2,1e-30)))

def chirp_choice(x,drift=.0):
    # A global coarse scan avoids treating the strongly oscillatory objective as unimodal.
    xx=np.unique(np.round(x.ravel(),8),return_counts=True)
    a,count=xx
    if drift:a=np.concatenate((a-drift,a,a+drift));count=np.tile(count,3)
    def fun(c):return cost(chirped(a,c),count)
    cmax=max(4.,4*np.max(abs(a))+4)
    grid=np.linspace(0,cmax,35)
    vals=np.array([fun(z) for z in grid]);j=int(np.argmin(vals))
    if j==0:return 0.,float(vals[0])
    ans=minimize_scalar(fun,bounds=(grid[max(0,j-1)],grid[min(len(grid)-1,j+1)]),method='bounded')
    return float(ans.x),float(ans.fun)

def piecewise_H(x,phase):
    m=len(phase);z=(np.arange(m)+.5)/m-.5
    return np.sinc(x/m)*np.mean(np.exp(1j*phase+2j*np.pi*x[...,None]*z),axis=-1)

def optimize_phase(x,m,chirp,drift=.04,edge_weight=.02):
    # One lithographic grating profile serves every pair and every matrix.
    # Smooth the objective over carrier/QPM drift and protect weakest pairs.
    xv=np.linspace(np.min(x)-drift,np.max(x)+drift,211)
    bins=(np.arange(m)+.5)/m-.5
    phase0=np.pi*chirp*bins**2
    dist,_=np.histogram(x.ravel(),bins=np.linspace(np.min(x)-drift,np.max(x)+drift,len(xv)+1),density=False)
    weights=dist+edge_weight*dist.mean()
    Z=np.sinc(xv/m)[:,None]*np.exp(2j*np.pi*xv[:,None]*bins)/m
    def f(v):
        cof=np.exp(1j*v);h=Z@cof;den=np.maximum(abs(h)**2,1e-17)
        val=np.average(1/den,weights=weights)
        dh=1j*Z*cof
        grad=np.average(-2*(h.conj()[:,None]*dh).real/den[:,None]**2,axis=0,weights=weights)
        return val,grad
    a=minimize(f,phase0,jac=True,method='L-BFGS-B',options={'maxiter':180,'ftol':1e-11})
    return a.x,float(a.fun)

def row(label,pitch,tp,ti,center='per-guide',optimized=False):
    x=mismatch(label,pitch,tp,ti,center);H=chirped(x,0)
    r=dict(chart=label,pitch_ghz=pitch,pump_minus_signal_ps=tp,idler_minus_signal_ps=ti,
           qpm_center=center,uniform=summarize(x,H))
    if optimized:
        c,_=chirp_choice(x,.04)
        r.update(chirp_cycles=c,chirped=summarize(x,chirped(x,c)))
        v,_=optimize_phase(x,12,c)
        r.update(optimized_phase_rad=v.tolist(),phase12=summarize(x,piecewise_H(x,v)))
    return r

def grids():
    for label in ('crt','contiguous','gap4','gap8'):
        for pitch in (12.5,25,40,50):
            for tp in (0.,.05,.1,.2,.3,.4,.5,.6,.8,1.):
                for ti in (0.,tp,2*tp,-.5,-1.,-2.):
                    yield row(label,pitch,tp,ti)

def coupons():
    for length in (.4,.7,1.,1.5,2.,3.,4.,6.,8.):
        tp=(KUMAR_N[0]-KUMAR_N[1])*length/C;ti=(KUMAR_N[2]-KUMAR_N[1])*length/C
        for label in ('crt','contiguous','gap8'):
            for pitch in (12.5,25,40,50):
                for center in ('shared','per-guide'):
                    r=row(label,pitch,tp,ti,center,optimized=True)
                    r['kumar_length_mm']=length
                    T=1000/pitch
                    # The measured number includes collection/setup losses. The
                    # L² extrapolation below is an explicitly lossless sensitivity.
                    r['lossless_peak_native_slope_per_pj']=5.6*(length/10)**2/(4*T)
                    for k in ('uniform','chirped','phase12'):
                        r[k]['lossless_effective_slope_per_pj']=r['lossless_peak_native_slope_per_pj']/r[k]['uniform_inverse_power']
                    yield r

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=('grid','coupon'));o=ap.parse_args()
    with (HERE/('phase-'+o.mode+'.jsonl')).open('w') as handle:
        for i,r in enumerate(coupons() if o.mode=='coupon' else grids()):
            handle.write(json.dumps(r)+'\n')
            if i%8==0:handle.flush()
