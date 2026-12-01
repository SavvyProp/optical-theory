"""Full color swaps driven by unitary Hankel pumps with a fixed rail chirp."""
import json
import sys
from datetime import datetime,timezone
from functools import lru_cache

import numpy as np
from scipy.optimize import minimize
from coherent_bands import OUT,dense,prepare_target,relative
from subvisits import HNU_DATA,HNU_IDLER

@lru_cache(None)
def geometry(n):
    i=np.arange(n)
    f=np.exp(2j*np.pi*np.outer(i,i)/n)/np.sqrt(n)
    # Alternate colors carry reverse chirps after each registered return.
    chirp=np.exp(1j*(np.sqrt(2)*i*i/n+np.sqrt(3)*i))
    flip=np.eye(n)[::-1]
    S=((1+1j)*np.eye(n)+(1-1j)*flip)/2
    return f,chirp,S,flip

def matrices(ph):
    n=ph.shape[1]; f,d,_,_=geometry(n)
    eig=np.exp(1j*ph)
    h=(f[None,:,:]*eig[:,None,:])@f.T
    chirps=[d.conj() if j%2==0 else d for j in range(len(h))]
    return eig,h,chirps

def objective(x,target,depth):
    n=len(target); ph=x.reshape(depth,n)
    l,h,d=matrices(ph);f=geometry(n)[0]
    ops=h*np.asarray(d)[:,:,None]
    pre=[np.eye(n,dtype=complex)]
    for op in ops: pre.append(op@pre[-1])
    E=pre[-1]-target; value=np.sum(abs(E)**2)/n
    adj=2*E/n
    g=np.empty_like(ph)
    for j in reversed(range(depth)):
        b=f.T@pre[j]@adj.conj().T@(d[j][:,None]*f)
        g[j]=np.real(np.diag(b)*1j*l[j])
        adj=ops[j].conj().T@adj
    return value,g.ravel()

def fit(w,depth,seed,maxiter=900):
    n=len(w);f,_,S,_=geometry(n)
    t,s=prepare_target(w)
    target=S@t@S.conj().T
    rg=np.random.default_rng(seed);x=rg.normal(size=(depth,n))
    res=minimize(objective,x.ravel(),args=(target,depth),jac=True,method='L-BFGS-B',
                 options={'maxiter':maxiter,'ftol':2e-15,'gtol':1e-9})
    return res.x.reshape(depth,n),s,int(res.nit)

def couple(q,a,h):
    left,z,right=np.linalg.svd(h,full_matrices=False)
    lq=right@q; la=left.conj().T@a
    return (right.conj().T@(np.cos(z)[:,None]*lq-np.sin(z)[:,None]*la),
            left@(np.sin(z)[:,None]*lq+np.cos(z)[:,None]*la))

def program(ph):
    _,h,_=matrices(ph)
    return [field*(np.pi/2) if j%2==0 else field.conj()*(np.pi/2) for j,field in enumerate(h)]

def pump_incidence(h):
    # Each numerical cyclic Hankel is reproduced by a finite nonperiodic
    # 2N-1-tooth source with explicitly duplicated wrap coefficients.
    return float(np.sum(abs(np.r_[h[0,:],h[-1,1:]])**2))

def native(ph,s,bits=None,drift=0.,jitter=0.,seed=0,amp_offset=0.,offband=0.):
    n=ph.shape[1];f,d,S,J=geometry(n);depth=len(ph)
    rg=np.random.default_rng(seed)
    pumps=program(ph)
    if bits:
        maximum=max(max(abs(h.real).max(),abs(h.imag).max()) for h in pumps)
        step=maximum/(2**(bits-1)-1)
        pumps=[(np.rint(h.real/step)+1j*np.rint(h.imag/step))*step for h in pumps]
    q=S.copy();a=np.zeros_like(q)
    q,a=couple(q,a,J*np.pi/4)
    for j,h in enumerate(pumps):
        if offband:
            ext=3; loc=np.arange(-ext,n+ext);idx=loc[:,None]+loc
            tap=np.r_[h[0,:],h[-1,1:]]
            mask=np.where((loc>=0)&(loc<n),1.,offband)
            outer=np.where((idx>=0)&(idx<2*n-1),tap[idx.clip(0,2*n-2)],0.)*np.outer(mask,mask)
            qq=np.pad(q,((ext,ext),(0,0)));aa=np.pad(a,((ext,ext),(0,0)))
            qq,aa=couple(qq,aa,outer*(1+amp_offset))
            q,a=qq[ext:ext+n],aa[ext:ext+n]
        else:
            q,a=couple(q,a,h*(1+amp_offset))
        q=d[:,None]*q
        a=d.conj()[:,None]*a*np.exp(1j*(drift+jitter*rg.normal()))
    # Successive full swaps accrue the same known gauge on both occupied rails.
    q,a=couple(q,a,-J*np.pi/4)
    return s*((-1)**(depth//2))*S.conj().T@q

def run(idx,parent):
    rng=np.random.default_rng(261126)
    ph=rng.random((6,4));w,_=dense(4,861);t,_=prepare_target(w);v=rng.normal(size=ph.size)
    eps=1e-6;l,g=objective(ph.ravel(),t,6)
    np.testing.assert_allclose(g@v,(objective(ph.ravel()+eps*v,t,6)[0]-objective(ph.ravel()-eps*v,t,6)[0])/(2*eps),rtol=2e-6)
    rows=[]
    for n in (4,8,12,16,24):
        w1,w2=dense(n,261126)
        for depth in (n,n+2,2*n):
            p,s,i=fit(w1,depth,3742+n)
            r,z,j=fit(w2,depth,2742+n)
            stress={}
            for name,kw in [('ideal',{}),('bits8',{'bits':8}),('static_1deg',{'drift':np.pi/180}),
                    ('static_1deg_phase_referenced',{'drift':np.pi/180}),('random_0.5deg',{'jitter':.5*np.pi/180}),
                    ('amp_3pct',{'amp_offset':.03}),('outer_0.1',{'offband':.1})]:
                A=native(p,s,seed=531,**kw);B=native(r,z,seed=643,**kw)
                if name.endswith('referenced'):
                    # All ideal native paths spend half the visits in each color.
                    A*=np.exp(-1j*kw['drift']*depth/2);B*=np.exp(-1j*kw['drift']*depth/2)
                stress[name]=dict(single=relative(A,w1),pair=relative(B@A,w2@w1))
            inc=sum(pump_incidence(H) for H in program(p))+2*(np.pi/4)**2
            pump=1000*inc/(.032*.25*n*n)
            il=(1-10**(-.5/10))*60000*(HNU_DATA+HNU_IDLER)/2/(n*.121)
            term=(1-1/s**2)*60000*HNU_DATA/(.121*n)
            remap=2*(1-10**(-.9/10))*60000*HNU_DATA/(n*.121)
            rows.append(dict(width=n,depth=depth,guide_visits=depth+2,pump_teeth=2*n-1,partial_pump_fj_mac=pump,
                conditional_partial_fj_mac=pump+il*(depth+2)+term+remap,
                conditional_fixed_17_adjacent=pump*(1+16*(1-.99*10**(-.8/10)))/17+il*(depth+2)+term+remap,
                conditional_fixed_17_long=pump+il*(depth+2)+term+remap,macs_per_guide_visit=n*n/(depth+2),
                installed_noninterleaved_1gvec_s_guides=int(np.ceil(.32*(depth+2))),additional_native_pair_couplers=n,
                iterations=[i,j],stress=stress))
    out=dict(sequence=idx,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent=parent,
        name="Phase-programmed unit-singular-value Hankel swaps and a fixed quadratic spectral delay",
        construction="Choose H=F diag(e^i phi) Fᵀ, with F the symmetric unitary DFT. H is symmetric, unitary and cyclic Hankel, requiring 2N−1 finite physical pump taps with repeated wrap coefficients. A pi/2 interaction then COMPLETELY exchanges two occupied color bands via H and −H*. Opposite rail chirps create noncommuting phase bases. One pi/4 reversal-pump splitter and its inverse launch and combine the rails. For even depth the native block is (U+J U* J)/2. Fixed native encoder S=P_even+iP_odd and decoder S† on bin pairs about reversal J give Re(S† U S). Compile S V(Σ+i sqrt(I−Σ²))Tᵀ S† from supplied real W=VΣTᵀ times restored headroom. The output linear operator on complex input is W. All-optical auxiliary and native packet, no amplitude-to-intensity extraction.",
        hypothesis="Full color exchange makes leakage of unknown static differential phase common mode and bounds pump angle per visit independent of width. A fixed pair of opposite chirps breaks the commutativity of cyclic Hankels.",
        falsifier="Use full transfer matrices on a pair of separately supplied dense targets; signed complex pump quantization, global phase referencing, random per-visit drift, 3% area error and neighboring modes stress exact full-swap behavior. Fixed-chirp finite-depth fits are numerical evidence only; generic width/depth compilation rate is unproven.",
        assumptions="One wide fabricated guide, two circulating colors, fixed dispersions, one native pair interferometer per bin pair at input and output, conditional 0.9 dB per basis changer and 0.5 dB per guide return. 60k photons/unit, both rail gains ideal 12.1% at their distinct colors, .032/pJ pump and 25% wall. Gain-bandwidth, pump backaction, chirp/control bias, coherent gain noise/saturation, and source filter selectivity unpriced. Equal mean color population through full swaps gives the inline energy proxy; endpoint splitter approximation included. Conditional fixed-W recharge assumes one dedicated short-return store per independent mask; long delay erases savings.",
        rows=rows)
    (OUT/f'proposal-{idx:03}.json').write_text(json.dumps(out,indent=2)+'\n')
    for x in rows:
        if x['width'] in (8,16):print(x['width'],x['depth'],x['stress']['ideal'],x['stress']['static_1deg_phase_referenced'],flush=True)
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2])
