"""Optimize the actual finite-band two-color block and differentiate phase/leakage stress."""
import json
from datetime import datetime,timezone
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from coherent_bands import OUT,dense,fit,native,relative,prepare_target,metrics

@lru_cache(None)
def geometry(n,outer):
    g=3 if outer else 0
    loc=np.arange(-g,n+g);i=loc[:,None]+loc;valid=(i>=0)&(i<2*n-1)
    gate=np.where((loc>=0)&(loc<n),1.,outer)
    return g,i.clip(0,2*n-2),np.outer(gate,gate)*valid

def loss1(flat,w,s,outer,phase):
    n=len(w);h=flat.reshape(-1,2*n-1);L=len(h)
    g,i,fac=geometry(n,outer);nn=len(i)
    vals,V=np.linalg.eigh(h[:,i]*fac)
    U=(V*np.exp(1j*vals)[:,None,:])@V.transpose(0,2,1)
    accepted=U[:,g:g+n,g:g+n]; q=np.eye(n,dtype=complex);a=np.zeros_like(q);pre=[]
    ph=np.exp(1j*phase)
    for op in accepted:
        pre.append((q,a));c,t=op.real,op.imag
        q,a=c@q-t@a,(t@q+c@a)*ph
    error=s*q-w; value=np.sum(abs(error)**2)/n
    qbar=2*s*error/n;abar=np.zeros_like(qbar);gh=np.empty_like(h)
    for l in reversed(range(L)):
        abar=abar*ph.conjugate();q0,a0=pre[l];op=accepted[l]
        gc=(qbar@q0.conj().T+abar@a0.conj().T).real
        gs=(-qbar@a0.conj().T+abar@q0.conj().T).real
        dd=np.zeros((nn,nn),complex);dd[g:g+n,g:g+n]=gc+1j*gs
        e=vals[l];v=V[l];d=1j*np.exp(.5j*(e[:,None]+e))*np.sinc((e[:,None]-e)/(2*np.pi))
        J=(v@((v.T@dd@v)*d.conj())@v.T).real*fac
        gh[l]=np.bincount(i.ravel(),J.ravel(),minlength=2*n-1)
        qbar,abar=op.real.T@qbar+op.imag.T@abar,-op.imag.T@qbar+op.real.T@abar
    return value,gh.ravel()

def objective(v,w,s,target_set,penalty):
    val=0.;grad=np.zeros_like(v)
    for a,b,weight in target_set:
        z,g=loss1(v,w,s,a,b);val+=weight*z;grad+=weight*g
    n=len(w)
    return val+penalty*np.sum(v*v)/n,grad+2*penalty*v/n

def check():
    rng=np.random.default_rng(672);w=dense(4,761)[0];s=np.linalg.norm(w,2)*1.02
    v=rng.normal(size=(5*7));d=rng.normal(size=len(v));ep=1e-6
    for outer,phi in ((0.,0.),(.12,.01)):
        l,g=loss1(v,w,s,outer,phi);up=loss1(v+ep*d,w,s,outer,phi)[0];dn=loss1(v-ep*d,w,s,outer,phi)[0]
        np.testing.assert_allclose(g@d,(up-dn)/(2*ep),rtol=5e-5,atol=1e-7)
        raw=native(v.reshape(-1,7),s,offband=outer,aux_phase_rad=phi)
        np.testing.assert_allclose(l,relative(raw,w)**2,atol=1e-12)

def main():
    check();rows=[]
    for n in (8,16,24,32):
        ws=dense(n,261126)
        for dep in (int(np.ceil(.67*n)),n):
            seeds=[fit(w,dep,19017+n*97+j,training='unitary',maxiter=450)[:2] for j,w in enumerate(ws)]
            for name,sc in [('nominal',[(0.,0.,1.)]),('instrument',[(0.,0.,.15),(.1,.01,.85)]),
                        ('interval',[(0.,0.,.1),(.08,.005,.25),(.14,.018,.65)])]:
                controls=[]
                for j,((h,s),w) in enumerate(zip(seeds,ws)):
                    res=minimize(objective,h.ravel(),args=(w,s,sc,.0006),jac=True,method='L-BFGS-B',
                          options={'maxiter':480,'ftol':2e-14,'gtol':3e-9})
                    controls.append((res.x.reshape(h.shape),s))
                points={}
                for tag,a,b,nb in [('ideal',0.,0.,None),('measured',.1,.01,8),('heldout',.125,.014,8),('range_top',.15,.02,9),
                                      ('unexpected_sign',.125,-.014,8)]:
                    A,B=[native(h,s,offband=a,aux_phase_rad=b,pump_bits=nb) for h,s in controls]
                    points[tag]=dict(one=relative(A,ws[0]),pair=relative(B@A,ws[1]@ws[0]))
                rows.append(dict(width=n,visits=dep,pump_teeth=2*n-1,training_strategy=name,stress=points,
                       pump_only_fj_mac=np.mean([1000*np.sum(h*h)/(.032*.25*n*n) for h,s in controls])))
        print(n,flush=True)
    d=dict(sequence=40,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='005/006/inverse-trials',
       name="Compile the physically filtered and phase-shifted native Hankel operator under several measured operating conditions",
       construction="Treat both color registers and six exterior modes in the actual Hamiltonian, then crop at the physically placed filter after each strong traversal and apply the color-phase drift. Differentiate the full complex native block wrt all real pump taps, including matrix exponentials, finite register projection and phase. Optimize two separately supplied matrices from independent ordinary-dilation seeds against ideal-only, single instrument perturbation, or a range of perturbations with mild energy regularization.",
       hypothesis="At width 32 the earlier nominal inverse search rarely passes when exterior participation and drift are measured together. Compiling the actual imperfect guide may absorb deterministic errors rather than adding post-hoc phase margins.",
       falsifier="Finite-difference gradient and independent native propagation checks; test held-out 8-bit tap quantization, intermediate and upper phase/outer-coupling combinations, and opposite drift sign on a true two-stage product.",
       assumptions="Loaded strong mode rotation still extrapolates .032/pJ; pump-only costs. This isolates linear known physical leakage and intercolor phase effects. Finite pump depletion, native gain, temporal bandwidth and independent matrix/phase variation are separate. Optical ports are collected original band on arbitrary complex input; familiar nominal precision improvements are insufficient by themselves for energy or cascadability qualification.",rows=rows)
    (OUT/'proposal-040.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
