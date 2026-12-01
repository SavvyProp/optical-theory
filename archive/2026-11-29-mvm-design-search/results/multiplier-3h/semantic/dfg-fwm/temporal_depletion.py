"""Four-field, photon-conserving BS propagation at every retarded time,
including all input/weight frequency cross terms and native output collection."""
from math import ceil,pi,sqrt
import numpy as np
from bs_modes import relative,record
from composite import targets
from distribute import public,stationary,EU
from parametric import adversaries


def solve(s0,p0,q0,gamma,steps_boost=1):
    # Variables are sqrt(pJ per 40 ps) in the frame of fixed input phases.
    # Empty idler and any complex x,p,q permit all four real magnitudes to be
    # propagated, preserving signed Rabi reversals. q is amplified, p consumed.
    s=s0.copy();a=np.zeros_like(s);p=np.broadcast_to(p0,s.shape).copy();q=np.broadcast_to(q0,s.shape).copy()
    smax=np.max(s);pm=np.max(p);qm=np.hypot(pm,np.max(q));um=min(smax,pm)
    scale=max(smax*qm,smax*pm,pm*qm,um*qm)
    steps=max(20,int(np.ceil(5*gamma*scale)))*steps_boost
    dt=gamma/steps
    def rhs(s,a,p,q):return (-a*p*q,s*p*q,-s*a*q,s*a*p)
    for _ in range(steps):
        k1=rhs(s,a,p,q)
        k2=rhs(s+.5*dt*k1[0],a+.5*dt*k1[1],p+.5*dt*k1[2],q+.5*dt*k1[3])
        k3=rhs(s+.5*dt*k2[0],a+.5*dt*k2[1],p+.5*dt*k2[2],q+.5*dt*k2[3])
        k4=rhs(s+dt*k3[0],a+dt*k3[1],p+dt*k3[2],q+dt*k3[3])
        s+=dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]);a+=dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
        p+=dt/6*(k1[2]+2*k2[2]+2*k3[2]+k4[2]);q+=dt/6*(k1[3]+2*k2[3]+2*k3[3]+k4[3])
    den=1+np.max(s0**2)+np.max(p0**2)+np.max(q0**2)
    inv=max(np.max(abs(s*s+a*a-s0*s0)),np.max(abs(p*p+a*a-p0*p0)),np.max(abs(q*q-a*a-q0*q0)))/den
    return a,p,q,float(inv),steps


def candidate_inputs(w,first):
    r=np.random.default_rng(724)
    x=r.uniform(-1,1,(7,w.shape[1]))+1j*r.uniform(-1,1,(7,w.shape[1]));x/=np.maximum(1,abs(x))
    ext=[np.ones(w.shape[1]),np.exp(-1j*np.angle(w[0])),np.exp(-1j*np.angle(w[1]))]
    for group in (0,len(first['parts'])//2):
        _,_,_,Ht=first['parts'][group];idx=int(np.argmax(abs(Ht)))
        phase=first['beta']-2*pi*idx*np.arange(w.shape[1])/len(Ht);ext.append(np.exp(1j*phase))
        qs=np.linspace(0,pi,61);sg=np.sign(np.cos(phase[None,:]+qs[:,None]));best=np.argmax(abs(sg@np.exp(-1j*phase)));ext.append(sg[best])
    return np.vstack([x,ext])


def one_layer(z,x,pre,epi,life,spent,steps_boost=1,reference_scale=1.):
    H=z['H'];m,n=H.shape;WEs,RE=stationary(z['parts'],epi,life)
    WEs,RE=WEs/reference_scale,RE*reference_scale
    post=z['greq']/pre;exit_trans=10**(-z['info']['loss_db']/10)/z['intrans']
    weights_phase=z['alpha'] if 'alpha' in z else None
    if weights_phase is None:raise ValueError('Need physical output gauge.')
    out=[];linear=[];invariants=[];ec=[];ref_overlap=[];shape_overlap=[];maxsteps=0
    for j,(frac,norm,pn,Ht) in enumerate(z['parts']):
        b=z['info']['b'];nr=min(b,m-j*b);L=len(pn)
        xp=np.fft.ifft(x*np.exp(-1j*z['beta']),n=L,axis=1)*L
        d=np.sqrt(EU*frac*z['intrans']*pre)*xp
        pp=np.sqrt(WEs[j])*pn/norm
        qq=np.full(L,np.sqrt(RE),complex)
        ds=abs(d);wp=abs(pp);ref=abs(qq)
        if spent=='weight':
            a,wm,rm,inv,ns=solve(ds,wp,ref,pi/epi,steps_boost)
        else:
            a,rm,wm,inv,ns=solve(ds,ref,wp,pi/epi,steps_boost)
        phase=np.exp(1j*(np.angle(xp)+np.angle(pn)))
        target=(n-1)+np.arange(nr)*n
        gain=np.sqrt(post*exit_trans/EU)*np.exp(-1j*weights_phase[j*b:j*b+nr])
        out.append(np.fft.fft(a*phase,axis=1)[:,target]/L*gain)
        linear.append(np.fft.fft(Ht*d,axis=1)[:,target]/L*gain)
        invs=inv;invariants.append(invs);maxsteps=max(ns,maxsteps)
        consumed=np.mean(a*a,axis=1)
        ec.append(consumed/(WEs[j] if spent=='weight' else RE))
        # Project each outgoing wave onto its initial spectrum, not merely
        # remaining total power. Mode-selective real gain would preserve this.
        rproj=np.mean(rm,axis=1)**2/RE
        wproj=abs(np.mean(wm*wp,axis=1))**2/WEs[j]**2
        ref_overlap.append(rproj);shape_overlap.append(wproj)
    mac=m*n
    return np.hstack(out),np.hstack(linear),dict(max_integrator_invariant=max(invariants),max_steps=maxsteps,
        max_actual_consumption_fraction=float(np.max(ec)),max_regular_consumption_fraction=float(np.max(np.array(ec)[:,:7])),
        worst_mode_matched_weight_energy_ratio=float(np.min(shape_overlap)),worst_mode_matched_reference_energy_ratio=float(np.min(ref_overlap)),
        mean_regular_matched_weight_energy_ratio=float(np.mean(np.array(shape_overlap)[:,:7])),
        mean_regular_matched_ref_energy_ratio=float(np.mean(np.array(ref_overlap)[:,:7])))


def prep(w,b,cap,k,method,its):
    from gauge import phases
    p=public(w,b,cap,k,method,its);alpha,beta=phases(w,b,method);p['alpha']=alpha
    assert np.allclose(beta,p['beta'])
    return p


def run(n,m,b,cap,k,kind,method,epi,life,spent,steps_boost=1):
    w,v=targets(n,m,kind);a=prep(w,b,cap,k,method,26);d=prep(v,b,cap,k,method,26)
    pre=max(1.,a['greq']/100,d['greq']/100)
    x=candidate_inputs(w,a)
    y,y0,sa=one_layer(a,x,pre,epi,life,spent,steps_boost)
    z,z0,sd=one_layer(d,y,pre,epi,life,spent,steps_boost)
    truth=x@w.T@v.T;ide=x@a['H'].T@d['H'].T
    assert relative(y0,x@a['H'].T)<4.e-5
    assert relative(z0,y@d['H'].T)<4.e-5
    per=np.linalg.norm(z-truth,axis=1)/np.maximum(np.linalg.norm(truth,axis=1),1.e-12)
    return dict(n=n,m=m,b=b,pump_cap=cap,kappa=k,target=kind,code=method,epi2_pj=epi,assumed_weight_life=life,depleted_control=spent,
        pre_gain_db=float(10*np.log10(pre)),max_post_gain_db=float(10*np.log10(max(a['greq'],d['greq'])/pre)),
        undepleted_independent_error=relative(ide[:7],truth[:7]),depleted_independent_error=relative(z[:7],truth[:7]),
        aggregate_aligned_error=relative(z[7:],truth[7:]),worst_per_vector_error=float(max(per)),
        best_per_vector_error=float(min(per)),pointwise_signed_or_complex_row_14_vector_errors=[float(f) for f in per],
        first=sa,second=sd,max_truth_native_field=float(np.max(abs(truth))),quantum_amplifier_noise_excluded=True)


def r17():
    rows=[run(n,m,b,cap,k,kind,method,epi,life,spent) for n,m,b,cap,k,kind,method in (
          (8,12,2,32,1.5,'dense','none'),(24,24,3,96,1.55,'dense','none'),
          (32,32,3,128,1.55,'nearly_constant','formal'),(64,64,3,256,1.6,'dense','none'),
          (64,64,3,256,1.55,'nearly_constant','formal'))
          for epi,life,spent in ((.3,1,'weight'),(1.,1,'weight'),(1.,17,'weight'),(1.,1,'reference'),(8.1923,1,'weight'))]
    record(17,parent=16,name='Fully depleted time-domain Bragg scattering on stored optical masks, calibrated fixed gain and crest-aligned legal vectors',
        hypothesis='Balanced whole-packet Manley–Rowe loading conceals strong temporal depletion for legal coherent inputs. Directly propagate local four-field dynamics before Fourier filtering to identify the attainable native matrix precision and reference-mode return.',
        construction='Use one shared reference, finite physical weight spectrum and optional compensated chirp supplied to each B-row mixer. Under group-velocity-matched broad phase matching, solve the coupled four real amplitudes at every retarded time point, with zero idler and arbitrary complex input/pump phases factored exactly. Each output is formed from the cascaded-BS idler at actual coarse Fourier addresses and reindexed to native y. Restore gain with real pre/post optical boosts, each capped at +20 dB. Separately test writer and reference as the photon-consuming pump.',
        falsifier='Enforce all three independent Manley–Rowe invariants for every sample/guide/slot and compare the small-signal full Fourier output against the independently compiled matrix. Propagate a second W on actual emitted complex fields. Stress seven independent ordinary input columns, three aligned/constant columns and four spectral-peak aligned complex/real vectors within unit coordinate bounds. Compare matched surviving energy of the true spectral pump mode with packet-wide total energy. Amplifier/quantum noise, extra Kerr processes, phase mismatch and electronics remain additional errors.',
        assumptions='All fields see equal propagation loss, allowing the common e^(−αL/2) output factor and χ³ effective length. Symbol is 40 ps, 25 GHz. Only the designated BS interaction is included. The 0.3, 1 and 8.19 pJ unit-rotation values are sensitivities. Reference warm across unrelated matrices and fixed physically held W1/W2 masks across 17 columns in balanced optical allocation, but each test column starts from precisely restored pumps to isolate single-visit depletion. Reusing a distorted pump without a perfect matched-mode reset requires a separate cavity simulation.',tested=rows)
if __name__=='__main__':r17()
