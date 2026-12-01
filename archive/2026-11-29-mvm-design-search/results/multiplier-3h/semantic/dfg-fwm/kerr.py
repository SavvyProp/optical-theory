"""Four-field complex BS-FWM including self- and cross-phase modulation.

The common 2γ Σ|Aj|² phase varies over the packet and must be put back before
FFT readout. A W-only finite-bandwidth compiler may remove its pump-only part.
"""
from math import pi
import numpy as np
from bs_modes import relative,record
from bounded_stress import make
from temporal_depletion import prep
from distribute import EU,stationary


def drive_factor(u,ref,kerr,km,spent):
    # z=κ q* p in integrated field units; P=|z|²/(κ² Q) in pJ.
    p=u/(km*km*ref);q=ref;delta=kerr*(q-p)*(1 if spent=='weight' else -1)
    return np.exp(1j*(2*kerr*(q+p)+.5*delta))*np.sinc(np.sqrt(u+(.5*delta)**2)/pi)


def small(z,ref,kerr,km,spent):return z*drive_factor(abs(z)**2,ref,kerr,km,spent)


def recompile(z0,ref,kerr,km,spent,cap,nb,goal,iters):
    L=len(z0);left=(cap-nb)//2;ids=np.arange(-left,cap-left)%L
    init=z0*np.exp(-1j*np.angle(drive_factor(abs(z0)**2,ref,kerr,km,spent)))
    sp=np.zeros(L,complex);sp[ids]=(np.fft.fft(init)/L)[ids];z=np.fft.ifft(sp)*L
    charge=lambda zz:(np.fft.fft(small(zz,ref,kerr,km,spent))/L)[:nb]-goal
    err=charge(z);best=np.linalg.norm(err)
    for _ in range(iters):
        u=abs(z)**2;g=drive_factor(u,ref,kerr,km,spent);du=1.e-5*(1+u)
        gp=(drive_factor(u+du,ref,kerr,km,spent)-g)/du
        e=np.zeros(L,complex);e[:nb]=err;et=np.fft.ifft(e)*L
        grad=np.conj(g)*et+2*z*np.real(np.conj(et)*z*gp)
        dp=np.fft.fft(grad)[ids]/L
        for a in (1.,.5,.25,.12,.05,.01,.002):
            p=sp.copy();p[ids]-=a*dp;zz=np.fft.ifft(p)*L;rr=charge(zz);sc=np.linalg.norm(rr)
            if sc<best*(1-1.e-12):sp,z,err,best=p,zz,rr,sc;break
        else:break
    return z,float(best/max(np.linalg.norm(goal),1.e-15))


def full_coupled(data,wp,rp,km,kerr):
    # Physical p is the annihilated light, q the stimulated light. All have
    # equal Kerr coefficients under the co-polarized isotropic-Kerr sensitivity.
    a=np.zeros_like(data);s=data.copy();p=np.broadcast_to(wp,s.shape).astype(complex);q=np.broadcast_to(rp,s.shape).astype(complex)
    tot=abs(s)**2+abs(p)**2+abs(q)**2
    # Removing a common phase per retarded time makes the high intensity
    # portion more stable; the removed time-varying factor is restored below.
    def rhs(s,a,p,q):
        return (1j*(km*a*q*np.conj(p)-kerr*abs(s)**2*s),
                1j*(km*s*p*np.conj(q)-kerr*abs(a)**2*a),
                1j*(km*a*q*np.conj(s)-kerr*abs(p)**2*p),
                1j*(km*s*p*np.conj(a)-kerr*abs(q)**2*q))
    maxp=float(np.max(tot));steps=max(28,int(np.ceil(6*(km+kerr)*maxp)));dt=1./steps
    for _ in range(steps):
        f1=rhs(s,a,p,q)
        f2=rhs(s+.5*dt*f1[0],a+.5*dt*f1[1],p+.5*dt*f1[2],q+.5*dt*f1[3])
        f3=rhs(s+.5*dt*f2[0],a+.5*dt*f2[1],p+.5*dt*f2[2],q+.5*dt*f2[3])
        f4=rhs(s+dt*f3[0],a+dt*f3[1],p+dt*f3[2],q+dt*f3[3])
        s+=dt/6*(f1[0]+2*f2[0]+2*f3[0]+f4[0]);a+=dt/6*(f1[1]+2*f2[1]+2*f3[1]+f4[1])
        p+=dt/6*(f1[2]+2*f2[2]+2*f3[2]+f4[2]);q+=dt/6*(f1[3]+2*f2[3]+2*f3[3]+f4[3])
    removed=np.exp(2j*kerr*tot)
    inv=max(np.max(abs(abs(s)**2+abs(a)**2-abs(data)**2)),np.max(abs(abs(p)**2+abs(a)**2-abs(wp)**2)),
            np.max(abs(abs(q)**2-abs(a)**2-abs(rp)**2)))/(1+maxp)
    return -1j*a*removed,p*removed,q*removed,float(inv)


def stage(z,x,pre,epi,spent,supp,correct):
    m,n=z['H'].shape;b=z['info']['b'];cap=z['info']['cap'];km=pi/epi;ks=supp*km/2
    nominal,ref=stationary(z['parts'],epi,17);q0=np.sqrt(ref)
    post=z['greq']/pre;etaout=10**(-z['info']['loss_db']/10)/z['intrans']
    H=[];linear=[];actual=[];cost=[];wmode=[];rmode=[];invs=[]
    for j,(f,norm,pn,ht) in enumerate(z['parts']):
        L=len(pn);goal=(np.fft.fft(ht)/L)[:b*n]
        if correct and supp:
            pn,err=recompile(pn,ref,ks,km,spent,cap,b*n,goal,22)
        p0=pn/(km*q0);wenergy=np.mean(abs(p0)**2);cost.append(wenergy/nominal[j])
        xp=np.fft.ifft(x*np.exp(-1j*z['beta']),n=L,axis=1)*L
        data=np.sqrt(EU*f*z['intrans']*pre)*xp
        if spent=='weight':
            out,po,qo,inv=full_coupled(data,p0,np.full(L,q0),km,ks)
        else:
            out,qo,po,inv=full_coupled(data,np.full(L,q0),np.conj(p0),km,ks);po=np.conj(po)
        nr=min(b,m-j*b);take=n-1+n*np.arange(nr);gain=np.sqrt(post*etaout/EU)*np.exp(-1j*z['alpha'][j*b:j*b+nr])
        actual.append(np.fft.fft(out,axis=1)[:,take]/L*gain)
        linear.append(np.fft.fft(small(pn,ref,ks,km,spent)*data,axis=1)[:,take]/L*gain)
        wmode.append(abs(np.mean(po*np.conj(p0),axis=1))**2/wenergy**2)
        rmode.append(abs(np.mean(qo,axis=1))**2/ref);invs.append(inv)
    return np.hstack(actual),np.hstack(linear),dict(max_invariant=max(invs),mean_recompiled_writer_energy_ratio=float(np.mean(cost)),
        min_matched_weight_energy_ratio=float(np.min(wmode)),min_matched_ref_energy_ratio=float(np.min(rmode)))


def test(n,b,cap,k,case,code,epi,supp,correct,spent):
    w,v,x,y0,z0=make(n,case,code);rg=np.random.default_rng(433)
    reg=rg.normal(size=(4,n))+1j*rg.normal(size=(4,n));reg/=np.max(np.maximum.reduce([abs(reg),abs(reg@w.T),abs(reg@w.T@v.T)]),axis=1)[:,None]
    xx=np.vstack([reg,x]);a=prep(w,b,cap,k,code,28);d=prep(v,b,cap,k,code,28);pre=max(1.,a['greq']/100,d['greq']/100)
    y,yl,fa=stage(a,xx,pre,epi,spent,supp,correct);zz,zl,fd=stage(d,y,pre,epi,spent,supp,correct)
    truth=xx@w.T@v.T
    return dict(n=n,b=b,cap=cap,kappa=k,Epi2=epi,kerr_relative=supp,static_compensation=correct,sacrificial=spent,case=case,code=code,
        ordinary_error=relative(zz[:-1],truth[:-1]),bounded_stress_error=relative(zz[-1],truth[-1]),
        single_first_small_signal_error=relative(yl,xx@w.T),first=fa,second=fd,
        max_public_ideal_coordinate=float(np.max(abs(truth))),max_measured_native_phase_error=float(np.angle(np.vdot(truth[-1],zz[-1]))))


def r23():
    data=[test(n,b,cap,k,case,code,epi,supp,correct,spent) for n,b,cap,k,case,code in (
       (8,2,32,1.55,'constant','none'),(16,2,40,1.65,'sign','formal'),(32,3,128,1.70,'constant','none'))
       for epi,supp,correct,spent in ((1.,0.,False,'weight'),(1.,.1,False,'weight'),(1.,.1,True,'weight'),
       (1.,1.,False,'weight'),(1.,1.,True,'weight'),(1.,1.,True,'reference'),(8.1923,1.,True,'weight'))]
    record(23,parent=18,name='W-only Kerr phase precompensation tested with four bright complex coupled fields',
      hypothesis='A finite-band W-only compiler can counteract deterministic pump XPM/SPM, but data-dependent temporal phase and multiwave depletion remain. Ordinary co-polarized Kerr strengthens these effects compared to the ideal exclusive energy-exchange interaction.',
      construction='Model ds/dz=iκ a q p* + iγ(|s|²+2Σothers|A|²)s, plus canonical permutations for idler and pumps. With common self/cross coefficients the total-intensity rotation is known from initial fields and restored before physical Fourier collection. For a weak signal derive h0(z)=z sinc(sqrt(|z|²+δ²/4)) exp[i(2γ(P+Q)+δ/2)], δ=γ(Q−P) for the writer-consuming orientation. Recompile the finite pump against target Fourier coefficients using this exact pump-only map, no held X. Then propagate the bright complex inputs and pumps through both actual cascaded modules, tracking their projected output modes.',
      falsifier='Compare suppressed χ³-phase terms, 10% and full co-polarized ratios with and without static finite-band compensation. Check all three Manley–Rowe invariants, the weak analytical phase and bounded full-rank inputs. A global phase is not necessarily removable when it depends on retarded time or the unknown X. Multiple output bands beyond the designated BS family and chromatic dispersion are missing, so successful cells need additional verification.',
      constraints='Same 25 GHz, brightness, two distributed native gains and 0.3 dB guide as 018. Relative co-polarized γ/κ=1/2; a 0.1 multiplier is a sensitivity for a different geometry, not a measured polarization factor. Source and pre/post phase mask energy remain unpriced. The static compiler may raise writer energy at fixed reference and counts that ratio. Original-mode survival is measured after exactly one loaded encounter; fixed/open-loop multiple-visit dynamics remain in 019.',tested=data)
if __name__=='__main__':r23()
