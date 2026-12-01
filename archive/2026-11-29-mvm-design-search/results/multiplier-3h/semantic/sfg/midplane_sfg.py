"""Reference data, pump and idler to the interaction midpoint to remove weak linear phase tilt."""
import argparse,json
from math import sqrt,pi
import numpy as np
from ordinary_diagonals import layout,flow
from spectral_dispersion import DispersiveMixer
from nonlinear_compiler import iterate
from serial_terminal import design
from inverse_program import PORT_PHOTONS,PHOTON_PJ,SOA,COUPLING,sampled_noise,relative
from resident_pump_energy import PumpRead,MVMCall,ReturnPath,evaluate

def weak_control():
    n=24;up=20;ns=n*up;ii,pp=8,58;fcenter=((3*2-1)*n-2)*.025/2
    t=np.arange(ns);d=np.exp(2j*pi*ii*t/ns)[None,:];p=np.exp(2j*pi*pp*t/ns);c=np.zeros_like(d)
    delay=[0.,.08,.2];fd=(n-1)*.025/2;df=ii*.025-fd;pf=pp*.025-fcenter
    mismatch=2*pi*(delay[0]*df+delay[1]*pf-delay[2]*(df+pf))
    vals={}
    for ref in ['end','mid']:
        m=DispersiveMixer(n,2,up,delay,[0.,0.,0.],64,pad_ps=0.,reference=ref,pump_center_thz=fcenter)
        z=m(d,p,c,4.,'weak')[1];qq=np.mean(z[0]*np.exp(-2j*pi*(ii+pp)*t/ns))/(2*COUPLING)
        expected=np.sinc(mismatch/(2*pi))*np.exp(-.5j*mismatch*(ref=='end'))
        np.testing.assert_allclose(qq,expected,rtol=2e-4,atol=2e-5)
        vals[ref]=[float(qq.real),float(qq.imag)]
    return vals
def test(n,k,l,db,bright,seed,tau,gdd,ref,chirp,calibrate,zsteps=10,outer=6):
    amp=10**(db/10);u,co=design(l,.65,3,.25,.08,.25,.3,groups=l);alpha=co.sum()/sqrt(l);rw=co*sqrt(l)/alpha;g=amp*alpha*alpha
    up=max(16,6*l+4);slope=4.;fp=((3*l-1)*n-2)*.025/2;dev=DispersiveMixer(n,l,up,[0.,.4*tau,tau],[0.,0.,gdd],zsteps,pad_ps=2.,reference=ref,pump_center_thz=fp,chirp=chirp)
    # Account for on-axis coupling lost by chirping a fixed-length QPM grating.
    z=(np.arange(zsteps)+.5)/zsteps;qp=np.mean(np.exp(1j*chirp*(z-.5)**2))
    def mk(w):
        p=layout(w,k,l,g,slope)
        return [(seq/qp,ends) for seq,ends in p]
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(12,n));t=x@ws[0].T;v=t@ws[1].T
    def fit(w):
        c,h,_=iterate(w.astype(complex),w,lambda b:flow(mk(b),np.eye(n),g,slope,rw,bright,'rotation',up=up,device=dev if calibrate else None)[0].T,outer,4)
        return mk(c),min(h)
    p,e=fit(ws[0]);q,e2=fit(ws[1])
    def real(p,x):return flow(p,x,g,slope,rw,bright,'depleted',up=up,device=dev)
    y,opt,_=real(p,x);z=real(q,y)[0];nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]));sf=sqrt(PORT_PHOTONS/bright)
    zn=real(q,y+sampled_noise(nr,y.shape,amp)*sf)[0]+sampled_noise(nr,y.shape,amp)*sf
    fixed=sum(u*u)/.032;sig=n*bright*PHOTON_PJ*(1-1/amp)/SOA
    def cost(ch):
        events=(MVMCall(i,n*n,sig,(PumpRead('W',i if ch else 0,opt,.99),PumpRead('end',0,fixed,1.))) for i in range(17))
        return evaluate(events,{'W':ReturnPath(.8),'end':ReturnPath(1.4)})
    f=cost(1);re=cost(0)
    return dict(width=n,k=k,lanes=l,db=db,brightness=bright,seed=seed,delay_spread_ps=tau,idler_gdd_ps2=gdd,
                phase_reference=ref,qpm_total_quadratic_phase=chirp,qpm_matched_power_factor=abs(qp)**2,device_aware_inverse=calibrate,
                split_steps=zsteps,outer_steps=outer,basis=[e,e2],pair_noisy=relative(zn,v),pair_det=relative(z,v),
                fresh_W_shared_terminal_fj=f['wall_fj_per_mac'],same17_fj=re['wall_fj_per_mac'],weak_control=weak_control())
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--width',type=int,default=48);a.add_argument('--delays',type=float,nargs='+',default=[.04,.1,.2])
    a.add_argument('--refs',nargs='+',default=['end','mid']);a.add_argument('--cal',nargs='+',type=int,default=[0,1]);a.add_argument('--chirp',nargs='+',type=float,default=[0.,8.]);s=a.parse_args()
    for tau in s.delays:
        for ref in s.refs:
            for chirp in s.chirp:
                for cal in s.cal:
                    print(json.dumps(test(s.width,2,2,25,100000,261126,tau,0.,ref,chirp,bool(cal)),allow_nan=False),flush=True)
