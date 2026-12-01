"""Linearized three-wave quantum fluctuations on conditioned coherent optical inputs."""
import json,math
from math import sqrt
import numpy as np
from ordinary_diagonals import flow,layout
from nonlinear_compiler import iterate
from packed_lanes import tap_guard
from packed_reservoir import Bank
from serial_terminal import design
from inverse_program import COUPLING,PHOTON_PJ,PUMP_PHOTON_FJ,SOA,relative
from grouped_circular_stress import to_time

def tangent(mean,noise,sl,steps):
    # The reference trajectory discards only the conjugating blocks. Its
    # remaining generator is anti-Hermitian and preserves vacuum covariance.
    h=COUPLING*sqrt(sl)/steps;active=np.array([1.,0.])[:,None,None]
    def deriv(a,b):
        d,p,c=a;dd,dp,dc=b
        da=(-p.conj()*c,-d.conj()*c,d*p)
        db=(-p.conj()*dc-active*c*dp.conj(),-d.conj()*dc-active*c*dd.conj(),d*dp+p*dd)
        return da,db
    def inc(x,dx,s):return tuple(a+s*b for a,b in zip(x,dx))
    def upd(x,a,b,c,d):return tuple(a0+(h/6)*(a1+2*a2+2*a3+a4) for a0,a1,a2,a3,a4 in zip(x,a,b,c,d))
    for _ in range(steps):
        a1,b1=deriv(mean,noise);a2,b2=deriv(inc(mean,a1,h/2),inc(noise,b1,h/2))
        a3,b3=deriv(inc(mean,a2,h/2),inc(noise,b2,h/2));a4,b4=deriv(inc(mean,a3,h),inc(noise,b3,h))
        mean=upd(mean,a1,a2,a3,a4);noise=upd(noise,b1,b2,b3,b4)
    return mean,noise
def check():
    mean=tuple(np.array([v],dtype=complex) for v in [1200+800j,10200-2200j,391+643j])
    vec=np.eye(6);z=vec[:,:3]+1j*vec[:,3:];noise=tuple(np.stack((v,v))[:,:,None] for v in z.T)
    _,b=tangent(mean,noise,4.,20)
    j=np.array([np.r_[b[i][0,:,0].real] for i in range(3)]+[np.r_[b[i][0,:,0].imag] for i in range(3)])
    om=np.block([[np.zeros((3,3)),np.eye(3)],[-np.eye(3),np.zeros((3,3))]])
    np.testing.assert_allclose(j@om@j.T,om,atol=1e-7)
    jp=np.array([b[i][1,:,0].real for i in range(3)]+[b[i][1,:,0].imag for i in range(3)])
    np.testing.assert_allclose(jp@jp.T,np.eye(6),atol=1e-7)

def panel(n,k,l,db,br,seed,sl,feedback,profile,calls=8,draws=20,up=12):
    h=n//(k*l);assert n%(k*l)==0;ns=n*up;ng=(h-1)*up;sz=ns+ng
    ga=10**(db/10);u,co=design(l,.65,3,.25,.08,.25,.3,groups=l);al=co.sum()/sqrt(l);rw=co*sqrt(l)/al;g=ga*al*al
    gen=np.random.default_rng(np.random.SeedSequence([seed,n]));w=gen.normal(size=(n,n));w/=np.linalg.norm(w,axis=1,keepdims=True)
    if profile=='correlated_W':w=.3*w+.7*w[:1,:];w/=np.linalg.norm(w,axis=1,keepdims=True)
    mk=lambda v:layout(v,k,l,g,sl);v,hist,_=iterate(w.astype(complex),w,lambda v:flow(mk(v),np.eye(n),g,sl,rw,br,'rotation',up=up)[0].T,12,3);prog=mk(v)
    xs=gen.uniform(-sqrt(3),sqrt(3),(calls,n))
    if profile=='crest':xs[:]=1.
    spec_rng=np.random.default_rng(seed+474);proj=Bank(n,l,up,.8,'.72',0.,0.,0.,gen);proj.indices=np.concatenate([np.arange(2*n-1)+3*a*n for a in range(l)])
    def project(z):
        shape=z.shape;return proj.project(z.reshape(-1,sz)).reshape(shape)
    def vacuum(count,scale):
        q=(spec_rng.normal(size=(draws,count))+1j*spec_rng.normal(size=(draws,count)))*scale/2
        return np.stack((q,q))
    cache={};remain=.72*10**(-.8/20);inj=(1-.72*10**(-.8/20))/sqrt(1-.72**2)
    records=[];old=None;source=0.;largest=0.
    for col,x in enumerate(xs):
        y=np.zeros(n,complex);yf=np.zeros((2,draws,n),complex)
        for b,(seq,ends) in enumerate(prog):
            d=tap_guard(to_time(x[None,:],ns)*sqrt(br/k),h-1,up,1.5,0.,.3)[0];c=np.zeros_like(d);dd=vacuum(sz,sqrt(ns));cc=vacuum(sz,sqrt(ns))
            for v,tones in enumerate(seq):
                key=(b,v);q=to_time(tones,ns);q=np.r_[q,q[:ng]];innoise=vacuum(sz,sqrt(ns))
                if feedback and key in cache:
                    coef,fluc=cache[key];p=remain*coef+(1-remain)*q
                    within=project(innoise);dp=remain*fluc+sqrt(1-remain**2)*within+innoise-within;cost=inj*inj
                else:p=q;dp=innoise;cost=1.
                source+=cost*np.sum(abs(q)**2)/ns*PUMP_PHOTON_FJ/1000
                old_nr=np.sum(abs(d)**2+abs(c)**2)
                ang=COUPLING*sqrt(sl)*max(np.max(abs(d)),np.max(abs(p)),np.max(abs(c)))
                (d,p,c),(dd,dp,cc)=tangent((d,p,c),(dd,dp,cc),sl,max(7,math.ceil(ang/.14)))
                largest=max(largest,abs(np.sum(abs(d)**2+abs(c)**2)/old_nr-1))
                if feedback:cache[key]=(project(p[None,:])[0],project(dp))
                if v+1<h:
                    td=10**(-.4/20);ti=10**(-.5/20);d*=td;c=np.pad(c[up:],(0,up))*ti
                    dd=td*dd+sqrt(1-td*td)*vacuum(sz,sqrt(ns))
                    cc=np.concatenate((cc[:,:,up:],vacuum(up,sqrt(ns))),axis=-1)*ti+sqrt(1-ti*ti)*vacuum(sz,sqrt(ns))
            ff=np.fft.fft(c[:ns])/ns;df=np.fft.fft(cc[:,:,:ns],axis=-1)/ns
            for a,end in enumerate(ends):
                ix=3*a*n+n-1+np.arange(n);transfer=co[a]*np.exp(-2j*np.pi*end*ix/n)/sqrt(k)
                y+=ff[ix]*transfer;yf+=df[:,:,ix]*transfer
        yf+=sqrt(1-sum(co*co))*vacuum(n,1.)
        # Common random-number reference eliminates the Monte Carlo error of
        # separately estimating the 1/2-photon shot-noise reference.
        full,pas=yf;diff=abs(full)**2-abs(pas)**2;per=diff.mean(axis=1)
        cross=(np.mean(full*old[0].conj()-pas*old[1].conj()) if old is not None else 0j);old=yf
        phot=np.sum(abs(y)**2)
        records.append(dict(col=col,passive_reference_wigner_variance_per_mode=np.mean(abs(pas)**2),excess_complex_variance_per_mode=np.mean(per),
                    trajectory_standard_error=np.std(per,ddof=1)/sqrt(draws),excess_real_variance=np.mean(full.real**2-pas.real**2),
                    excess_imag_variance=np.mean(full.imag**2-pas.imag**2),consecutive_mode_covariance_excess=[cross.real,cross.imag],
                    conditional_mean_field_relative_error=relative((y*sqrt(ga/br))[None,:],(x@w.T)[None,:]),conditional_raw_signal_photons=phot))
    avg=np.mean([r['excess_complex_variance_per_mode'] for r in records]);sig=n*br*PHOTON_PJ*(1-1/ga)/SOA
    end=sum(u*u)/(.008*sl)/.25*(1+(calls-1)*(1-10**(-1.4/10)))/calls
    return dict(n=n,k=k,l=l,db=db,brightness=br,slope=sl,seed=seed,W_feedback=feedback,profile=profile,independent_vacuum_trajectories=draws,calls=calls,
                linearized_three_wave_check_max_mean_Manley_drift=largest,optical_floor_ase_photons_per_native_mode=ga-1,
                paired_excess_native_input_variance_before_amp=avg,relative_increase_in_output_variance_vs_quantum_limited_ase=ga*avg/(ga-1),
                modeled_energy_fj=(sig+end+source/.25/calls)*1000/n**2,compute_visits=n//l,terminal_visits=3*l,active_teeth=l*(2*n-1),span_thz=((3*l-1)*n-2)*.025,
                records=records,note='Gaussian linearization around true mean three-wave fields in every SFG visit. Passive vacuum injected at all signal loops, returned pump modal projections, splitter and terminal losses. Native DFG treated as passive frequency converter at the fluctuation level. Phase-insensitive quantum-limited amplifier reporting only. Results do not certify nonlinear multimode quantum hardware.')
if __name__=='__main__':
    check()
    for n,k,l in [(24,2,2),(48,2,2),(32,4,1)]:
        for profile in ['dense','crest','correlated_W']:
            for fb in [False,True]:
                for seed in [101,159]:
                    print(json.dumps(panel(n,k,l,25,100000,seed,4.,fb,profile,calls=17,draws=16),allow_nan=False),flush=True)
