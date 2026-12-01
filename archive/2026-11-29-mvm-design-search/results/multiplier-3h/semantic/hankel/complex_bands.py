"""Complex-valued dense optical MVM in one native beam, without IQ projection.

Complex pump taps make a symplectic 2N-mode coupler. For arbitrary complex A
with singular values <=1, the native block of a unitary symplectic dilation
is A: use A=U Sigma V* and B=U sqrt(1-Sigma²)V^T in [A,B;-B*,A*].
"""
import json
from datetime import datetime,timezone
import numpy as np
from scipy.optimize import minimize
from coherent_bands import OUT, indices, relative

def dilation(w,margin):
    u,d,vt=np.linalg.svd(w)
    scale=max(1.,float(d[0])*margin)
    a=w/scale
    b=(u*np.sqrt(np.maximum(1-(d/scale)**2,0)))@vt.conj()
    S=np.block([[a,b],[-b.conj(),a.conj()]])
    np.testing.assert_allclose(S.conj().T@S,np.eye(2*len(w)),atol=2e-13)
    return S,scale

def generators(h):
    m,var=h.shape; n=var//2+1
    H=h[:,indices(n)]
    G=np.zeros((m,2*n,2*n),complex)
    G[:,n:,:n]=H
    G[:,:n,n:]=H.conj().transpose(0,2,1)
    return G

def rotations(h):
    g=generators(h)
    eig,b=np.linalg.eigh(g)
    return eig,b,(b*np.exp(1j*eig)[:,None,:])@b.conj().transpose(0,2,1)

def obj(v,w,s,target,reg):
    n=len(w)
    h=v.reshape(-1,2*n-1,2); h=h[:,:,0]+1j*h[:,:,1]
    eig,b,op=rotations(h)
    pref=[np.eye(2*n,dtype=complex)]
    for o in op:pref.append(o@pref[-1])
    if target is None:
        a=s*pref[-1][:n,:n]-w;delta=np.zeros_like(pref[-1]);delta[:n,:n]=2*s*a/n
        loss=float(np.sum(abs(a)**2)/n)
    else:
        a=pref[-1]-target;delta=a/n;loss=float(np.sum(abs(a)**2)/(2*n))
    gh=[]
    for j in reversed(range(len(h))):
        e=eig[j];V=b[j]
        cur=V.conj().T@delta@pref[j].conj().T@V
        div=1j*np.exp(.5j*(e[:,None]+e))*np.sinc((e[:,None]-e)/(2*np.pi))
        J=V@(cur*div.conj())@V.conj().T
        val=J[n:,:n]+J[:n,n:].conj().T
        g=(np.bincount(indices(n).ravel(),val.real.ravel(),minlength=2*n-1)
           +1j*np.bincount(indices(n).ravel(),val.imag.ravel(),minlength=2*n-1))
        gh.append(g)
        delta=op[j].conj().T@delta
    gh=np.asarray(gh[::-1])+2*reg*h/n
    return loss+reg*np.sum(abs(h)**2)/n,np.stack((gh.real,gh.imag),axis=-1).ravel()

def field(h,s,n,bits=None,phase=0.):
    if bits:
        step=np.max([np.max(abs(h.real)),np.max(abs(h.imag))])/(2**(bits-1)-1)
        h=step*(np.round(h.real/step)+1j*np.round(h.imag/step))
    _,_,ops=rotations(h)
    z=np.eye(2*n,n,dtype=complex)
    for op in ops:
        z=op@z; z[n:]*=np.exp(1j*phase)
    return s*z[:n]

def fit(w,depth,seed,kind):
    rng=np.random.default_rng(seed); n=len(w)
    S,s=dilation(w,1.02); h=rng.normal(0,.4/np.sqrt(n),(depth,2*n-1,2))
    result=minimize(obj,h.ravel(),args=(w,s,S if kind=='dilation' else None,.0001),jac=True,
                    method='L-BFGS-B',options=dict(maxiter=600,ftol=1e-12,gtol=1e-9))
    h=result.x.reshape(depth,2*n-1,2)
    return h[:,:,0]+1j*h[:,:,1],s,int(result.nit)

def lie_rank(n):
    controls=1j*generators(np.vstack((np.eye(2*n-1),1j*np.eye(2*n-1))))
    basis=[]
    def add(mat):
        # Anti-Hermitian Lie vectors with a real linear span.
        v=mat.copy()
        for b in basis:v-=np.vdot(b,v).real*b
        norm=np.linalg.norm(v)
        if norm>1e-8:
            basis.append(v/norm)
    for g in controls:add(g)
    at=0
    while at<len(basis):
        v=basis[at];at+=1
        for g in controls:add(v@g-g@v)
    return len(basis)

def run(number,parent):
    rng=np.random.default_rng(26112605)
    w=rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)); w/=np.linalg.norm(w,axis=1,keepdims=True)
    h=rng.normal(size=(4*5*2)); d=rng.normal(size=h.shape)
    T,s=dilation(w,1.02);ep=1e-6
    for t in (None,T):
        _,g=obj(h,w,s,t,.002); a=obj(h+ep*d,w,s,t,.002)[0]; b=obj(h-ep*d,w,s,t,.002)[0]
        np.testing.assert_allclose(g@d,(a-b)/(2*ep),rtol=1e-5,atol=2e-7)
    rows=[]
    for n in (4,8,12):
        rr=np.random.default_rng(np.random.SeedSequence([261126,n]))
        ws=rr.normal(size=(2,n,n))+1j*rr.normal(size=(2,n,n))
        ws/=np.linalg.norm(ws,axis=2,keepdims=True)
        for depth in (n//2+1,n):
            for kind in ('dilation','native'):
                pg=[fit(w,depth,261126+n+i,kind) for i,w in enumerate(ws)]
                h,s,nit=pg[0]; g,z,_=pg[1]
                tests={}
                for bits,phi in ((None,0),(8,0),(10,.003),(None,.02)):
                    a=field(h,s,n,bits,phi);b=field(g,z,n,bits,phi)
                    tests[f'{bits}_bits_{phi}_rad']=dict(single=relative(a,ws[0]),pair=relative(b@a,ws[1]@ws[0]))
                rows.append(dict(width=n,depth=depth,training=kind,iterations=nit,pump_teeth=2*n-1,
                                 useful_complex_macs_per_visit=n*n/depth,fresh_pump_fj_per_complex_mac=1000*np.sum(abs(h)**2)/(.25*.032*n*n),
                                 tests=tests))
    ranks={str(n):dict(observed=lie_rank(n),symplectic_dimension=n*(2*n+1)) for n in (2,3,4,5)}
    out=dict(sequence=number,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent=parent,
             name="Complex two-band Hankel control for native complex dense matrices and columns",
             construction="Use independently shaped complex pump amplitudes in reciprocal selected symmetric Hankel coupling K. The 2N-mode generator is i[0,K*;K,0]. Its unitary has [A,B;-conj(B),conj(A)] structure. For any dense complex W/s=U Sigma V*, choose A=W/s and B=U sqrt(1-Sigma²) V^T: the desired native band is the full complex linear W x. Ancillary band starts empty and is discarded once per complete matrix. No per-vector real quadrature readout.",
             hypothesis="Generators spanning all real/imaginary Hankel taps generate compact symplectic transformations, giving arbitrary complex native A at unrestricted depth. Exact dimension of their commutator Lie span is computed at small widths and compared with n(2n+1); general controllability requires the induction over the edges of the Hankel star.",
             falsifier="Compile two independently supplied complex Gaussian matrices and cascade as optical complex amplitudes. Challenge finite pump bit depth and a common differential phase. Empirical fitted depth is not an exact synthesis guarantee.",
             scope="Pump only at 4x matched .008/pJ, 25% wall efficiency. One complex MAC is reported per complex weight and complex input; it is not ranked directly versus scalar real MAC. Fresh pump comb per pass; unchanged matrix across operation columns can retain per-mask weights only with a demonstrated route (use prior .99/0.8 dB conditional ledger). No verified saturated native gain or broad-band isolation.",
             lie_rank=ranks,rows=rows)
    (OUT/f'proposal-{number:03}.json').write_text(json.dumps(out,indent=2)+'\n')
    print(ranks,flush=True)
    for row in rows: print(row['width'],row['depth'],row['training'],row['tests']['None_bits_0_rad']['pair'],flush=True)
if __name__=='__main__':
    import sys
    run(int(sys.argv[1]),sys.argv[2])
