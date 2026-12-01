"""Fixed longitudinal QPM phases to linearize the response to directly supplied pump masks."""
import argparse,json
from math import sqrt,pi
import numpy as np
from scipy.optimize import least_squares
from ordinary_diagonals import layout,flow
from serial_terminal import design
from inverse_program import relative,COUPLING,PORT_PHOTONS,PHOTON_PJ,SOA,sampled_noise
from grouped_circular_stress import depleted
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def sections(params,n):
    a=params[:n];w=np.exp(a-np.max(a));w/=sum(w)
    ph=np.r_[0.,params[n:]];h=np.sum(w*np.exp(1j*ph))
    return w,np.exp(1j*ph)*np.exp(-1j*np.angle(h)),abs(h)
def transfer(fra,ph,h,theta):
    d=np.ones_like(theta,dtype=complex);c=np.zeros_like(d)
    for a,p in zip(fra,ph):
        z=theta*a/h;t=np.sin(z)*p;co=np.cos(z)
        d,c=d*co-t.conj()*c,d*t+c*co
    return d,c
def optimize(n,max_theta,price):
    if n==1:return np.ones(1),np.ones(1,dtype=complex),1.
    theta=np.linspace(.01,max_theta,150);rng=np.random.default_rng(171+n)
    def residual(x):
        w,p,h=sections(x,n);d,c=transfer(w,p,max(h,.01),theta)
        # Physical port transfer stays unitary at every pump. Translate and
        # compare the full complex U, including the phase of surviving data.
        target=np.clip(theta,0,1)
        return np.r_[c.real-target,c.imag,d.imag*.8,np.full(12,sqrt(price)*max(0,1/max(h,.01)-1))]
    best=None
    for j in range(12):
        x=np.r_[rng.uniform(-.4,.4,n),rng.uniform(-pi,pi,n-1)]
        fit=least_squares(residual,x,bounds=(np.r_[[-2.]*n,[-pi]*(n-1)],np.r_[[2.]*n,[pi]*(n-1)]),max_nfev=100)
        if best is None or fit.cost<best.cost:best=fit
    return sections(best.x,n)
class Device:
    def __init__(self,fr,ph):self.fr=fr;self.ph=ph
    def __call__(self,d,p,c,slope,mode):
        for i,(a,phase) in enumerate(zip(self.fr,self.ph)):
            local=p*phase
            if mode=='depleted':
                nd,nc=depleted(d,local,c,slope*a*a,10)
                if i+1<len(self.fr):
                    pp,_=depleted(np.broadcast_to(local,d.shape),d,c,slope*a*a,10);p=pp*phase.conjugate()
                d,c=nd,nc
            else:
                z=COUPLING*sqrt(slope)*a*abs(local);v=COUPLING*sqrt(slope)*a*local*np.sinc(z/pi)
                d,c=d*np.cos(z)-v.conj()*c,d*v+c*np.cos(z)
        return d,c
def test(n,k,l,db,bright,seed,sec,theta,price,coef,program_scale=1.):
    g0=10**(db/10);u,co=design(l,.65,3,.25,.08,.25,.3,groups=l);alpha=co.sum()/sqrt(l);rw=co*sqrt(l)/alpha
    g=g0*alpha**2;fr,ph,eff=coef;dv=Device(fr,ph);slope=4.;up=24
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(18,n));t=x@ws[0].T;v=t@ws[1].T
    prog=[[(z/eff*program_scale,e) for z,e in layout(w,k,l,g,slope)] for w in ws]
    def sim(p,x):return flow(p,x,g,slope,rw,bright,'depleted',up=up,device=dv)
    y,wp,_=sim(prog[0],x);z=sim(prog[1],y)[0];nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]));sf=sqrt(PORT_PHOTONS/bright)
    zn=sim(prog[1],y+sampled_noise(nr,y.shape,g0)*sf)[0]+sampled_noise(nr,y.shape,g0)*sf
    fixed=sum(u*u)/.032;sig=n*bright*PHOTON_PJ*(1-1/g0)/SOA
    def cost(ch):
        seq=(MVMCall(i,n*n,sig,(PumpRead('W',i if ch else 0,wp,.99),PumpRead('end',0,fixed,1.))) for i in range(17))
        return evaluate(seq,{'W':ReturnPath(.8),'end':ReturnPath(1.4)})
    fresh=cost(1);res=cost(0)
    return dict(width=n,k=k,lanes=l,gain_db=db,brightness=bright,seed=seed,sections=sec,theta_target=theta,price_penalty=price,
                fractions=fr.tolist(),local_qpm_phases_rad=np.angle(ph).tolist(),effective_weak_amplitude=eff,
                matrix_independent_scale=program_scale,direct_raw_diagonal_fourier_weight_program=True,
                pair_noisy=relative(zn,v),pair_deterministic=relative(z,v),single_expected=np.sqrt((np.sum(abs(y-t)**2)+(g0-1)/bright*y.size)/np.sum(abs(t)**2)),
                freshW_fj=fresh['wall_fj_per_mac'],same17_fj=res['wall_fj_per_mac'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=48);p.add_argument('--seeds',type=int,nargs='+',default=[101,117,159,211]);v=p.parse_args()
    for sec,th,pr in [(1,.7,0.),(3,.65,.001),(3,1.1,.005),(5,.8,.001),(5,1.1,.01)]:
        cfg=optimize(sec,th,pr)
        for scale in [1.,1.15,1.35]:
            for seed in v.seeds:
                print(json.dumps(test(v.width,2,2,25,100000,seed,sec,th,pr,cfg,scale),allow_nan=False),flush=True)
