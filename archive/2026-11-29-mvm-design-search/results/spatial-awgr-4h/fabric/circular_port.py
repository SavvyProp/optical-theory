"""Whole-field active time wraps for physical Fourier-arm routers and small CRT banks.

Each nonzero delayed Fourier arm has a timed gate and one extra native-period
storage path. The gated prefix uses two switch traversals; its suffix uses one.
Finite transfer near the switching boundary diverts light to the discarded
period. The retained window never receives an ideal spectral projection.
"""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import prod
import numpy as np
from scipy.special import ndtr
from hierarchy import CRTRouter


@lru_cache(maxsize=128)
def blocks(radices,index):
    m=prod(radices);r=radices[index]
    rest=[j for j in range(len(radices)) if j!=index]
    slots={}
    for i in range(m):
        key=tuple(i%radices[j] for j in rest)
        slots.setdefault(key,[None]*r)[i%r]=i
    return np.asarray(list(slots.values()))


def gate_state(t,hold,edge,extinction_db):
    angle=np.arctan(10**(-extinction_db/20));swing=np.pi/2-2*angle
    if edge>0:
        level=1-ndtr((t-hold)*2.5631/edge)+ndtr((t-1)*2.5631/edge)
    else:level=np.where((t>=hold)&(t<1),0.,1.)
    phase=angle+swing*level
    return np.cos(phase),np.sin(phase)


def transfer(t,d,pitch,edge,loss,extinction_db=40.,loop_db=.015,model='feedback'):
    gain=10**(-loss/20);duration=edge*pitch/1000
    if model=='one-seam':
        w=gain*np.where(t<d,gain,1.)
        if duration:w*=np.sin(np.pi/2*np.clip(.5+abs((t-d+.5)%1-.5)/duration,.5,1.))**2
        return w
    # A DFG output phasor wants e^(-i 2π f*d). Store the first (1-d)
    # fraction of the incoming T packet and retime the gate-plane output to
    # [(1-d)T,(2-d)T). The last d*T segment bypasses storage. Gate recovery
    # at T matters when that bar pulse is comparable to the EO edge.
    hold=1.-d;u=(t-d)%1
    c0,s0=gate_state(u,hold,duration,extinction_db)
    _,s1=gate_state(u+1,hold,duration,extinction_db)
    return np.where(u<hold,gain**2*10**(-loop_db/20)*s0*s1,gain*c0)


def stage_apply(x,st,scale,offset,pitch,edge,loss,adjoint=False,model='feedback'):
    # x shape [v,banks,r,nt]. All banks of this physical digit currently
    # share characterized arm phase/timing; disjoint groups carry separate light.
    r,n=x.shape[-2:];f=np.fft.fftfreq(n)*n;t=(np.arange(n)+.5)/n
    tau=(np.arange(r)/r+np.asarray(st.delay_fraction_error or (0.,)*r))/scale
    phi=np.asarray(st.arm_phase or (0.,)*r)+2*np.pi*offset*tau
    amp=10**(-(st.loss_db+np.asarray(st.arm_loss_db or (0.,)*r))/20)
    timing=np.exp(1j*(phi[:,None]-2*np.pi*tau[:,None]*f))*amp[:,None]
    a=np.fft.fft(x,axis=-2,norm='ortho')
    y=a if adjoint else np.fft.ifft(np.fft.fft(a,axis=-1)*timing,axis=-1)
    for j in range(0 if abs(tau[0])>.1 else 1,r):
        d=tau[j]%1
        tw=transfer(t,d,pitch,edge,loss,model=model)
        y[:,:,j]*=tw
    if adjoint:y=np.fft.ifft(np.fft.fft(y,axis=-1)*timing.conj(),axis=-1)
    return np.fft.ifft(y,axis=-2,norm='ortho')


def flow(raw,router,scale=1,offset=0.,*,pitch=25.,edge_ps=1.5,switch_db=.03,adjoint=False,model='feedback'):
    """Return all physical rail fields after every digit's real gate transfer."""
    st=router.stages if hasattr(router,'stages') else (router,)
    rad=tuple(s.m for s in st);m=prod(rad);x=np.asarray(raw)
    if x.ndim!=3 or x.shape[1]!=m or any(a.flat for a in st):
        raise ValueError('Active commutators support bare finite Fourier-arm routers and a full native packet.')
    sequence=range(len(st)-1,-1,-1) if adjoint else range(len(st))
    for i in sequence:
        a=st[i]
        labels=blocks(rad,i);next_x=np.empty_like(x)
        next_x[:,labels]=stage_apply(x[:,labels],a,scale,offset,pitch,edge_ps,switch_db,adjoint,model)
        x=next_x
    return x


def calibrated(router,scale,offset,pitch,edge,loss,nt,model='feedback'):
    """Time-mean complex transmission of the known switch inside each eigenarm.

    This can be determined from single-tone optical through measurements. It
    calibrates only the diagonal/mean; actual edge sidebands are propagated.
    """
    st=router.stages if hasattr(router,'stages') else (router,);out=[];trans=10**(-loss/20)
    for a in st:
        z=np.asarray(a.arm_loss_db or (0.,)*a.m).copy();t=(np.arange(nt)+.5)/nt
        tau=(np.arange(a.m)/a.m+np.asarray(a.delay_fraction_error or (0.,)*a.m))/scale
        for j in range(0 if abs(tau[0])>.1 else 1,a.m):
            d=tau[j]%1;w=transfer(t,d,pitch,edge,loss,model=model)
            z[j]-=20*np.log10(w.mean())
        out.append(replace(a,arm_loss_db=tuple(z)))
    return CRTRouter(tuple(out))


def test():
    from routed_compiler import SpectralRouter
    rng=np.random.default_rng(47);err=[]
    for rad in [(2,),(4,),(8,),(2,5),(3,4)]:
        m=prod(rad);n=256
        a=CRTRouter(tuple(SpectralRouter(r,loss_db=.27,arm_phase=tuple(rng.normal(size=r)*.15)) for r in rad))
        x=rng.normal(size=(3,m,n))+1j*rng.normal(size=(3,m,n))
        for scale,offset in [(1,0.),(m,(m-1)/2)]:
            y=flow(x,a,scale,offset,edge_ps=0.,switch_db=0.,model='one-seam')
            p=np.arange(m);f=np.fft.fftfreq(n)*n
            mat=a.cyclic((f-offset)/scale)[(p[:,None]-p[None,:])%m]
            ref=np.fft.ifft(np.einsum('pqf,vqf->vpf',mat,np.fft.fft(x)),axis=2)
            err.append(float(np.max(abs(y-ref))))
            assert err[-1]<1e-12
            z=rng.normal(size=x.shape)+1j*rng.normal(size=x.shape)
            args=dict(pitch=25.,edge_ps=2.3,switch_db=.24)
            y=flow(x,a,scale,offset,**args);ad=flow(z,a,scale,offset,adjoint=True,**args)
            assert abs(np.vdot(z,y)-np.vdot(ad,x))<1e-9
    print('All fine and coarse CRT commutators against full independent frequency transfer',max(err))

if __name__=='__main__':test()
