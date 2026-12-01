"""Refine all mask teeth against the full isolated waveform, on a fixed energy sphere."""
import numpy as np
import torch as th
from loaded_test import r,fb,l
th.set_num_threads(1)
th.set_num_interop_threads(1)
def tensor(x):
    return th.as_tensor(x,dtype=th.complex128)
def kernel(center):
    # Translate the causal, zero-initial-state two-pole operator into an FFT convolution.
    ns=l.NS
    a=np.tan(np.pi*r.BW*40/ns)
    pole=(1-a)/(1+a)
    t=np.arange(ns*2)
    resp=(t+1)*pole**t
    resp=np.convolve(resp,[1,2,1])[:2*ns]*(a/(1+a))**2
    osc=np.exp(2j*np.pi*center*np.arange(ns)/ns)
    return tensor(osc),tensor(np.fft.fft(resp)),round(1/a)
def filt(x,k):
    osc,h,dt=k
    wave=th.fft.ifft(th.fft.fft(x*osc.conj(),n=2*l.NS)*h)
    return wave[:,dt:dt+l.NS]*osc
def rotate(d,c,q):
    angle=q.abs()
    cross=q*th.sinc(angle/np.pi)
    co=angle.cos()
    return co*d-cross.conj()*c,cross*d+co*c
def refine(w,p,seed,iters=35):
    ns=l.NS
    # Scale parameters to comparable unitless pump-to-field coupling angles.
    k=l.COUPLING*np.sqrt(l.SLOPE)
    a0=tensor(np.stack([np.fft.fft(q[:,:ns],axis=1)[:,:127]/ns*k for _,q in p]))
    a=th.nn.Parameter(a0.clone())
    norm=a0.norm().detach()
    def projected():return a*(norm/a.norm())
    opt=th.optim.Adam([a],lr=.00016)
    kr=kernel(1.5*(r.N-1))
    kn=kernel(.5*(r.N-1))
    t=np.arange(ns)
    from scipy.special import ndtr
    crop=tensor(ndtr((t+.5)*40/ns*2.563/1.5)*ndtr((ns-t-.5)*40/ns*2.563/1.5))
    down=tensor(np.exp(-2j*np.pi*(r.N-1)*t/ns))
    loss=10**(-np.array(l.DB)/20)
    rng=np.random.default_rng(seed)
    def to_time(z): return th.fft.ifft(z,n=ns)*ns
    def forward(m,x):
        drive=to_time(m).repeat(1,1,2)
        base=to_time(x).repeat(1,2)*np.sqrt(l.BRIGHT)/2
        total=0
        for b in range(2):
            d=base
            c=th.zeros_like(d)
            for v,q in enumerate(drive[b]):
                # Midpoint estimate of pump depletion; verification uses archived adaptive RK.
                dm,cm=rotate(d,c,q/2)
                qm=q-.5*k*k*dm.conj()*cm
                d,c=rotate(d,c,qm)
                if v<32:
                    d=d*loss[0]
                    if b==0:c=th.nn.functional.pad(c[:,l.UP:],(0,l.UP))*loss[1]
                    else:c=th.nn.functional.pad(c[:,:-l.UP],(l.UP,0))*loss[1]
            total=total+c[:,ns//2:3*ns//2]*crop/np.sqrt(2)
        raw=filt(total*l.PASS,kr)*down
        # Single reference is much brighter than the idler.
        pre=raw*np.sqrt(l.ETA/l.BRIGHT)
        e=pre.abs().square()*l.BRIGHT*fb.PHOTON_PJ/ns
        g=10**(r.DB/10)
        cout=30*th.log1p(g*th.expm1(th.cumsum(e,dim=1)/30))
        deltas=th.diff(cout,prepend=th.zeros_like(cout[:,:1]))
        return filt(pre*th.sqrt(th.clamp(deltas/th.clamp(e,min=1e-24),min=1.)),kn)
    for it in range(iters):
        x=(rng.normal(size=(4,r.N))+1j*rng.normal(size=(4,r.N)))/np.sqrt(2)
        # The same compiler sees a mixture of signed and complex training probes.
        x[:2]=x[:2].real*np.sqrt(2)
        goal=to_time(tensor(x@w.T))
        got=forward(projected(),tensor(x))
        power=goal.abs().square().mean()
        scale=(got.conj()*goal).real.mean()/got.abs().square().mean()
        err=(scale*got-goal).abs().square().mean()/power+.1*(scale-1)**2
        opt.zero_grad()
        err.backward()
        opt.step()
    v=projected().detach().numpy()/k
    return [(s,np.tile(l.to_time(b,ns),(1,2))) for (s,_),b in zip(p,v)]
