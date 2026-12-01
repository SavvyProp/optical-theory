"""One-shot BS-FWM tile, including a separately priced mono reference.

The optical Hamiltonian assumes four distinguishable envelopes and isolation of
other Kerr quartets. Kerr self/cross-phase sensitivity is included. Equal
working-pump energy E_pi2/2 per arm gives one pi/2 single-mode exchange. This is
the convention in the archived temporal_depletion.py. It does not establish a
physical native-mode converter or a terminal optical frequency translator.
"""
import json
import numpy as np
from scipy.optimize import minimize_scalar
from loaded import HERE,PHOTON,SOA,SOURCE,norms
from packet_projection import add_comb
from phase_aperture import geometry
from native_filter import rows

def mix(s,i,p,r,gamma,steps,kerr):
    # Complex generalization of the archive's real-positive envelope equations.
    def rhs(ss,ii,pp,rr):
        sm=-ii*pp.conj()*rr
        im=ss*pp*rr.conj()
        pm=-ii*ss.conj()*rr
        rm=ss*ii.conj()*pp
        if kerr:
            t=2*(abs(ss)**2+abs(ii)**2+abs(pp)**2+abs(rr)**2)
            ch=.5j*kerr
            sm+=ch*(t-abs(ss)**2)*ss;im+=ch*(t-abs(ii)**2)*ii
            pm+=ch*(t-abs(pp)**2)*pp;rm+=ch*(t-abs(rr)**2)*rr
        return np.array((sm,im,pm,rm))
    s,i,p,r=np.broadcast_arrays(s,i,p,r)
    v=np.stack((s,i,p,r)).copy()
    dt=gamma/steps
    for _ in range(steps):
        a=rhs(*v);b=rhs(*(v+dt*a/2));c=rhs(*(v+dt*b/2));d=rhs(*(v+dt*c))
        v+=dt/6*(a+2*b+2*c+d)
    return v

def rate(R,loss):
    r=10**(-loss/20)
    def fn(u):return (1+(R-1)*(1-u*r)**2)/(R*(1-u*u))
    zz=minimize_scalar(fn,bounds=(0,.996),method='bounded') if R>1 else None
    return (zz.x,zz.fun) if zz is not None else (0.,1.)

def trial(epi=8.1923,db=29.,bright=180000,R=96,Rref=96,seed=412,kind='dense',load='ordinary',
          kerr=1.,steps=24,ns=256,training=8,mode='block',compiled=True,mixer=mix,extra_visit_db=0):
    rng=np.random.default_rng(seed);f,xy,yx=geometry('crt')
    sidx=np.flatnonzero(xy==2);oidx=np.flatnonzero(yx==3);xb=f[sidx]-35;yb=f[oidx]-35
    W=rows(kind,rng)[np.ix_(oidx,sidx)]
    if mode=='local':
        den=np.linalg.norm(W,axis=1,keepdims=True);W/=np.where(den,den,1.)
    n=8;m=8;G=10**(db/10)
    sig_power=(10**(-(1.4+extra_visit_db)/40)/np.sqrt(2))**2
    hop=10**(-(.15+extra_visit_db)*7/20)
    output_field=np.sqrt(sig_power)*hop
    gamma=np.pi/epi;unit=np.sqrt(bright*PHOTON)
    u,uw=rate(R,1.08);ur,ref_rate=rate(Rref,1.08)
    q=yb[:,None]-xb[None,:]
    assert len(set(q.ravel()))==64
    spec=W.astype(complex).copy()
    def weights(c):
        # Product of pump energies set by the weak Hamiltonian; optimize power
        # split with unequal resident lifetimes. The lasers deliver BOTH fields.
        need=np.linalg.norm(c)/(np.sqrt(G*sig_power)*output_field*gamma)
        er=need*np.sqrt(uw/ref_rate)
        v=c/(np.sqrt(G*sig_power*er)*output_field*gamma)
        return add_comb(v.ravel(),q.ravel(),ns),float(er)
    X=add_comb(np.eye(n),xb,ns)*1e-6*unit*np.sqrt(sig_power)
    # Compile the selected local basis with undepleted/data-weak pumps, including
    # pump-only Kerr phase. Retain exactly 64 populated pump teeth throughout.
    fit=[]
    for k in range(8 if compiled else 1):
        pp,er=weights(spec);r=np.sqrt(er)*np.ones_like(pp)
        _,a0,_,_=mixer(X,np.zeros_like(X),pp,r,gamma,steps,kerr)
        op=(np.fft.fft(a0,axis=-1)[:,yb%ns]/ns).T*np.sqrt(G)*output_field/(unit*1e-6)
        err=np.linalg.norm(op-W)/np.linalg.norm(W)
        fit.append(float(err))
        if k==0 or err<best[0]:best=err,pp.copy(),er
        if err>fit[0]*1.5:break
        # Correct only sampled coefficients; common phase estimated from the
        # actual optical response prevents an unsafe update near pi rotation.
        jphase=np.angle(np.vdot(spec,op))
        spec+=.70*np.exp(-1j*jphase)*(W-op)
    _,pp,er=best
    r=np.sqrt(er)*np.ones_like(pp)
    xv=rng.uniform(-np.sqrt(3),np.sqrt(3),(12,n))
    if load=='ones':xv[:]=1.
    if load=='weak':xv*=.1
    if load=='complex':xv=(xv+1j*rng.normal(size=xv.shape))/np.sqrt(2)
    xw=add_comb(xv,xb,ns)*unit*np.sqrt(sig_power)
    s,a,pout,rout=mixer(xw,np.zeros_like(xw),pp,r,gamma,steps,kerr)
    got=np.fft.fft(a,axis=-1)[:,yb%ns]/ns*np.sqrt(G)*output_field/unit
    y=xv@W.T;den=norms(y)
    # One static coherent return source trained on DIFFERENT data than test.
    xt=rng.uniform(-np.sqrt(3),np.sqrt(3),(training,n))
    xtr=add_comb(xt,xb,ns)*unit*np.sqrt(sig_power)
    _,_,pt,rt=mixer(xtr,np.zeros_like(xtr),pp,r,gamma,steps,kerr)
    rho=10**(-1.08/20)
    def rail(v,mean,R,u):
        f=norms(v)/ns/SOURCE
        warm=norms(v-u*rho*mean)/ns/SOURCE/max(1-u*u,1e-12)
        physical=f/(1-u*u)
        return f,(physical+(R-1)*warm)/R
    fw,credit_w=rail(pp,pt.mean(axis=0),R,u)
    fr,credit_r=rail(r,rt.mean(axis=0),Rref,ur)
    fresh_direct=fw+fr
    # Advance a second independent vector with the actual shape of retained
    # pumps. Keep both envelopes, including their parasitic nonlinear phase.
    p2=pp+u*rho*(pout-pt.mean(axis=0));r2=r+ur*rho*(rout-rt.mean(axis=0))
    xu=rng.uniform(-np.sqrt(3),np.sqrt(3),xv.shape) if load=='ordinary' else xv
    xv2=add_comb(xu,xb,ns)*unit*np.sqrt(sig_power)
    _,au,_,_=mixer(xv2,np.zeros_like(xv2),p2,r2,gamma,steps,kerr)
    b=np.fft.fft(au,axis=-1)[:,yb%ns]/ns*np.sqrt(G)*output_field/unit;yu=xu@W.T
    return dict(epi2_pj=epi,db=db,brightness=bright,seed=seed,kind=kind,load=load,weight_life=R,reference_life=Rref,
        kerr_scaling=kerr,local_compiler=compiled,mode=mode,selected_modes=8,steps=steps,weight_teeth=64,reference_teeth=1,
        local_basis_error_history=fit,loaded_single_rms=float(np.sqrt(norms(got-y)/max(den,1e-15))),
        next_independent_vector_rms=float(np.sqrt(norms(b-yu)/max(norms(yu),1e-15))),
        next_absolute_error_per_coordinate=float(np.sqrt(norms(b-yu)/yu.size)),
        grouped_one_shot_source_fresh_wall_pj=fresh_direct,working_weight_wall_pj=credit_w,
        working_ref_wall_pj=credit_r,sixty_four_equal_weighted_tile_pump_fj_per_dense_mac=(credit_w+credit_r)*1000/64,
        weight_optical_depletion=float(1-norms(pout)/(len(xv)*norms(pp))),
        reference_optical_depletion=float(1-norms(rout)/(len(xv)*norms(r))),
        signal_cumulative_phase_distortion=float(np.sqrt(norms(s-xw)/norms(xw))),
        ideal_native_amp_pj_per_full64=64*bright*PHOTON*(1-1/G)/SOA)
if __name__=='__main__':
    with (HERE/'bs-fwm.jsonl').open('w') as out:
        for epi in (1.,3.,8.1923):
            for k in (0.,1.):
                for db in (26.,29.):
                    for R in (1,96):
                        for load,kind in (('ordinary','dense'),('complex','dense'),('ones','dense'),('ones','aligned')):
                            r=trial(epi=epi,kerr=k,db=db,R=R,load=load,kind=kind)
                            out.write(json.dumps(r)+'\n');out.flush()
