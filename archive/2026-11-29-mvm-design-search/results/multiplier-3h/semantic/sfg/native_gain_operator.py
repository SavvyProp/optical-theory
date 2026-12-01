"""Worst directional native gain of the full local two-quadrature MVM Jacobian."""
import json
from math import sqrt
import numpy as np
from ordinary_diagonals import layout,flow
from nonlinear_compiler import iterate
from serial_terminal import design
from inverse_program import PORT_PHOTONS,PHOTON_PJ,SOA,relative
from resident_pump_energy import PumpRead,MVMCall,ReturnPath,evaluate

def embed(w):return np.block([[w.real,-w.imag],[w.imag,w.real]])
def coords(x):return np.r_[x.real,x.imag]
def fields(x):return x[:len(x)//2]+1j*x[len(x)//2:]
def support_metrics(mat,j,frac):
    u,s,vt=np.linalg.svd(mat,full_matrices=False);keep=s>=frac*s[0];u=u[:,keep];v=vt[keep].T;s=s[keep]
    response=u.T@j@v/s[None,:];lam,vec=np.linalg.eigh((response+response.T)/2)
    worst=v@(vec[:,0]/s);worst/=np.linalg.norm(worst)
    ref=mat@worst;out=j@worst
    return dict(relative_singular_cutoff=frac,directions=len(s),smallest_kept_target_singular=s[-1],minimum_inphase_projected_field_gain=lam[0],
                amplitude_margin_db_for_unity=(-20*np.log10(lam[0]) if lam[0]>0 else None),maximum_inphase_projected_field_gain=lam[-1],
                complex_error_norm_on_worst_direction=np.linalg.norm(out-ref)/np.linalg.norm(ref),
                directional_absolute_error=np.linalg.norm(out-ref)),worst

def panel(n,k,l,db,br,seed,profile,scale=1.,slope=4.,stepsize=5e-4):
    ga=10**(db/10);u,c=design(l,.65,3,.25,.08,.25,.3,groups=l);a=c.sum()/sqrt(l);rw=c*sqrt(l)/a;g=ga*a*a;fixed=sum(u*u)/(.008*slope)
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));w=rng.normal(size=(n,n));w/=np.linalg.norm(w,axis=1,keepdims=True)
    if profile=='correlated':w=.3*w+.7*w[:1];w/=np.linalg.norm(w,axis=1,keepdims=True)
    if profile=='orthogonal':w=np.linalg.qr(w)[0]
    if profile=='complex':w=w+1j*rng.normal(size=w.shape)/sqrt(n);w/=np.linalg.norm(w,axis=1,keepdims=True)
    mk=lambda v:layout(v,k,l,g,slope)
    v,h,_=iterate(w.astype(complex)*scale,w*scale,lambda b:flow(mk(b),np.eye(n),g,slope,rw,br,'rotation')[0].T,15,4)
    p=mk(v);dense=rng.uniform(-sqrt(3),sqrt(3),n);flat=np.ones(n);f=np.arange(n);peak=np.sign(np.cos(2*np.pi*(3+.23)*f/n));mat=embed(w)
    probes=[('origin',np.zeros(n)),('iid',dense),('all_ones',flat),('bounded_phase_crest',peak)]
    results=[]
    for label,x in probes:
        ampl=stepsize
        directions=np.concatenate((np.eye(n),1j*np.eye(n)),axis=0)
        delta=directions*ampl
        both=np.vstack((x+delta,x-delta,x[None,:],x[None,:]))
        y,wp,_=flow(p,both,g,slope,rw,br,'depleted')
        dy=(y[:2*n]-y[2*n:4*n])/(2*ampl);jac=np.concatenate((dy.real,dy.imag),axis=1).T
        cond=[];checks=[]
        for cut in [1e-10,.01,.05,.1,.25]:
            met,worst=support_metrics(mat,jac,cut);ww=fields(worst);delta2=ampl*.24
            a2=flow(p,np.stack((x+ww*delta2,x-ww*delta2)),g,slope,rw,br,'depleted')[0];jd=coords((a2[0]-a2[1])/(2*delta2))
            checks.append(np.linalg.norm(jd-jac@worst)/max(np.linalg.norm(jd),1e-16));cond.append(met)
        ideal=x@w.T
        gain=float(abs(np.vdot(ideal,y[-1])/np.vdot(ideal,ideal))) if np.linalg.norm(ideal)>0 else None
        results.append(dict(label=label,local_jacobian_real_dimensions=2*n,whole_vector_projected_field_gain=gain,operator_absolute_spectral_error=np.linalg.norm(jac-mat,2),
                       operator_relative_frobenius=relative(jac,mat),worst_direction_finite_difference_crosschecks=checks,supports=cond))
    sig=n*br*PHOTON_PJ*(1-1/ga)/SOA
    def price(ch):
        return evaluate((MVMCall(i,n*n,sig,(PumpRead('W',i if ch else 0,wp,.99),PumpRead('end',0,fixed,1.))) for i in range(17)),{'W':ReturnPath(.8),'end':ReturnPath(1.4)})['wall_fj_per_mac']
    return dict(n=n,k=k,l=l,db=db,brightness=br,seed=seed,profile=profile,pump_target_amplitude_bias=scale,slope=slope,fit_error=min(h),fresh_W_fj=price(1),same17_fj=price(0),
                source_teeth=l*(2*n-1),span_thz=((3*l-1)*n-2)*.025,compute_visits=sum(len(z) for z,_ in p),terminal_visits=l*3,port_metrics=results)
if __name__=='__main__':
    for n,k,l in [(48,2,2),(64,4,1),(32,2,2)]:
        for seed in [101,159]:
            for profile in ['orthogonal','dense','correlated','complex']:
                for scale in [1.,1.05,1.15]:
                    print(json.dumps(panel(n,k,l,25,100000,seed,profile,scale),allow_nan=False),flush=True)
