"""Symmetric dynamical lift of the measured N-way pump Hamiltonian.
The model conserves total pump energy exactly while its program mode can drift.
"""
from math import pi,ceil
import numpy as np
from bs_modes import relative,record
from distribute import EU
from nway import eigenprogram
from composite import targets
from bounded_stress import make


def lift(s,p,g,steps_mul=1):
    s=s.copy();p=np.broadcast_to(p,s.shape).copy()
    s0=abs(s)**2;p0=abs(p)**2
    steps=max(14,ceil(5*g*float((s0+p0).sum(axis=1).max())))*steps_mul
    dt=g/steps
    def rhs(s,p):
        dot=(p.conj()*s).sum(axis=1)[:,None]
        return (1j*(p*dot-1.5*abs(p)**2*s),1j*(s*dot.conj()-1.5*abs(s)**2*p))
    for _ in range(steps):
        a,b=rhs(s,p);c,d=rhs(s+.5*dt*a,p+.5*dt*b)
        e,f=rhs(s+.5*dt*c,p+.5*dt*d);h,k=rhs(s+dt*e,p+dt*f)
        s+=dt*(a+2*c+2*e+h)/6;p+=dt*(b+2*d+2*f+k)/6
    ss=abs(s)**2;pp=abs(p)**2;den=1+(s0+p0).sum(axis=1).max()
    inv=max(np.max(abs((ss-s0).sum(axis=1))),np.max(abs((pp-p0).sum(axis=1))),np.max(abs(ss+pp-s0-p0)))/den
    return s,p,float(inv)


def make_steps(u,method):
    glob,ps=eigenprogram(u);seq=[]
    for theta,v in ps:
        D=abs(v)**2;P=np.outer(v,v.conj())
        comm=np.sqrt(max(0.,np.sum(D**3)-np.sum(D**2)**2))
        q=1 if method=='strang1' else 2 if method=='strang2' else min(12,max(1,ceil(np.sqrt(theta**3*comm/.10))))
        ang=theta/q;phase=np.exp(1j*.75*ang*D)
        ev,vec=np.linalg.eigh(P-1.5*np.diag(D))
        B=phase[:,None]*((vec*np.exp(1j*ang*ev))@vec.conj().T)*phase[None,:]
        seq.extend((ang,v,phase,B) for _ in range(q))
    return glob,seq


def unit(u,x,method,epi,loss,check):
    glob,seq=make_steps(u,method);n=len(u)
    y=x*np.sqrt(EU);lin=x.astype(complex);h=np.eye(n,dtype=complex);a=10**(-loss/20)
    age=0;invs=[];penergy=0.;matched=[];amp=0.
    for j,(theta,v,D,B) in enumerate(seq):
        p0=v*np.sqrt(epi*theta/pi)
        y,p,inv=lift(y*D,p0,pi/epi);y*=D*a;lin=lin@B.T*a;h=B@h;age+=1
        prob=abs(p@p0.conj())**2/np.vdot(p0,p0).real**2
        matched.append(prob);invs.append(inv);penergy+=np.vdot(p0,p0).real
        if age==check or j==len(seq)-1:
            gain=a**(-2*age);amp+=(gain-1)*np.mean(np.sum(abs(y)**2,axis=1))/.121
            y*=np.sqrt(gain);lin*=np.sqrt(gain);age=0
    return y*np.exp(1j*glob)/np.sqrt(EU),lin*np.exp(1j*glob),h*np.exp(1j*glob),dict(visits=len(seq),pump_pj=float(penergy),
        amp_wall_pj=float(amp),minimum_pump_mode_energy_fraction=float(np.min(matched)) if matched else 1.,
        typical_pump_mode_energy_fraction=float(np.median(matched)) if matched else 1.,
        max_three_invariant=max(invs,default=0.),max_per_booster_gain_db=loss*min(check,len(seq)),
        ideal_total_pump_energy_fraction=1.)


def one(w,x,method,epi,loss,check,gauged=None):
    n=w.shape[1];m=w.shape[0]
    if n==m and np.linalg.norm(w@w.conj().T-np.eye(n))<1.e-8:
        y,small,h,z=unit(w,x,method,epi,loss,check)
        return y,small,h,[z],0.
    if gauged is None:u,s,v=np.linalg.svd(w,full_matrices=True)
    else:u,s,v=gauged
    a,a0,hv,r=unit(v,x,method,epi,loss,check);di=np.zeros((m,n));j=np.arange(len(s));di[j,j]=s
    b,b0,hu,z=unit(u,a@di.T,method,epi,loss,check);hh=hu@di@hv
    gs=max(1.,max(s)**2);extra=(1-1/gs)*EU*np.mean(np.sum(abs(a@di.T)**2,axis=1))/.121
    return b,x@hh.T,hh,[r,z],extra


def panel(n,kind,method,epi,loss,check):
    if kind=='bounded_orthogonal':w,v,peak,_,_=make(n,'constant','none')
    else:w,v=targets(n,n,kind);peak=np.ones(n)
    rg=np.random.default_rng(513);x=rg.uniform(-1,1,(7,n))+1j*rg.uniform(-1,1,(7,n));x=np.vstack([x,peak, np.exp(-1j*np.angle(w[0]))])
    factor=np.max(np.maximum.reduce([abs(x),abs(x@w.T),abs(x@w.T@v.T)]),axis=1)
    x/=np.maximum(1,factor)[:,None]; truth=x@w.T@v.T
    y,_,h,rs,ae1=one(w,x,method,epi,loss,check);z,_,d,ds,ae2=one(v,y,method,epi,loss,check)
    small=x@h.T@d.T;arr=rs+ds
    e=1000*(sum(s['pump_pj']/.25+s['amp_wall_pj'] for s in arr)+ae1+ae2)/(2*n*n)
    return dict(n=n,kind=kind,method=method,epi2_pj=epi,loss_db=loss,checkpoint_spacing=check,
       held_public_max=float(max(np.max(abs(xx)) for xx in (x,x@w.T,truth))),undepleted_basis=relative(d@h,v@w),
       loaded_ordinary=relative(z[:7],truth[:7]),loaded_bounded_peak=relative(z[7],truth[7]),
       all_loaded=relative(z,truth),pump_amp_cold_fj_mac=e,first=rs,second=ds,
       max_invariant=max(a['max_three_invariant'] for a in arr),
       minimum_returned_program_fraction=min(a['minimum_pump_mode_energy_fraction'] for a in arr))


def r24():
    rows=[panel(n,kind,method,e,loss,check) for n in (8,16,32) for kind in ('dense','bounded_orthogonal')
        for method,e,loss,check in (('strang1',1.,.4,12),('strang2',.3,.4,12),('strang2',1.,.4,12),
        ('strang2',3.,.4,12),('strang2',8.1923,1.7,10),('adaptive',1.,.4,12))]
    record(24,parent=20,name='Bright loaded N-way FWM with conserved pump energy but explicit loss of the programmed supermode',
       hypothesis='An all-to-all number-conserving scattering guide retains total pump photons but can redistribute them across teeth and distort programmed phases. Lift the selective-pair Hamiltonian to a nonlinear two-register exchange and test the actual native field and mode overlap.',
       construction='Use the semiclassical Hamiltonian proportional to |p†s|²−1.5Σ|p_j|²|s_j|². Its signal equation with fixed p matches the Oliver et al. pump-dependent generator used in 020. Differentiate the same Hamiltonian with respect to the pump to obtain its coherent backaction. Propagate every spectral component as a complex field for each dense eigenfactor. Split tied-diagonal correction across 1,2 or adaptive symmetric intervals. A contraction uses SVD and spectral transmission; a unitary W is compiled directly without a redundant second unitary bank. Charge cold pump and exact coherent restoration under the bounded test trace.',
       falsifier='Validate summed signal and pumped photon numbers separately and n_signal,j+n_pump,j for every spectral coordinate. Track matching to the original *complex* pump shape, along with full bounded native fields across two independent W modules. Pump energy equal to launch is an insufficient criterion for reuse when either here drops. This symmetric loaded lift is a proposed physically consistent model, not an experimental identification of all pump-pump and self-Kerr terms; targeted measurements and phase-match verification are mandatory before claiming this regime.',
       constraints='25 GHz selective pairwise coupling is assumed; previous 020 documents the 400 GHz three-way proof. Finite guide loss and periodic scalar boosters ≤20dB by schedule. No cross-family mixing / amplifier noise / phase shaper energy in deterministic trials. Fresh and 17 stored programs require a separate physical return ledger; matched fractions here remove automatic near-unity reuse credit.',tested=rows)
if __name__=='__main__':r24()
