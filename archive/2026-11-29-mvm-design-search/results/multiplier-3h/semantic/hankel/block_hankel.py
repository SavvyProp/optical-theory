"""Native programmable rank-r reflectors, using r orthogonal Hankel idler rows per visit."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy.optimize import minimize
from reflectors import OUT,dense,relative
from talbot_xpm import unitary_target,optics

def parts(m,select):
    F=optics(m)[0];sign=np.ones(m);sign[select]=-1
    B=F.conj().T@(sign[:,None]*F)
    support=abs(B)>1e-9
    shared=(support.astype(int)@support.astype(int).T)>0
    unseen=set(range(m));components=[]
    while unseen:
        stack=[min(unseen)];seen=set()
        while stack:
            i=stack.pop()
            if i in seen:continue
            seen.add(i);stack.extend(np.flatnonzero(shared[i]).tolist())
        components.append(sorted(seen));unseen-=seen
    return F,B,components

def sets(m,mode):
    if mode=='one':return np.array([0])
    if mode=='half':return np.arange(m//2)
    if mode=='half_minus':return np.arange(max(1,m//2-1))
    if mode=='irregular':
        rng=np.random.default_rng(180+m);return np.sort(rng.choice(m,m//2,replace=False))
    raise ValueError(mode)

def fit_objective(x,T,B,L):
    m=len(T);phase=x.reshape(L,m);d=np.exp(1j*phase)
    ops=d.conj()[:,:,None]*B[None,:,:]*d[:,None,:]
    pre=[np.eye(m,dtype=complex)]
    for U in ops:pre.append(U@pre[-1])
    res=pre[-1]-T;loss=np.sum(abs(res)**2)/m;adj=2*res/m;g=np.empty_like(phase)
    for j in reversed(range(L)):
        P=pre[j]@adj.conj().T
        g[j]=np.real(1j*(np.diag(P@ops[j])-np.diag(ops[j]@P)))
        adj=ops[j].conj().T@adj
    return loss,g.ravel()

def compile_w(w,select,L,seed,effort=700):
    m=2*len(w);target,s=unitary_target(w)
    F,B,_=parts(m,select)
    # unitary_target already gives the dilation in Fourier coordinates.
    correction=(np.pi*(len(select)*L%2)-np.angle(np.linalg.det(target)))/m
    target=target*np.exp(1j*correction)
    rg=np.random.default_rng(seed);x=rg.uniform(-np.pi,np.pi,(L,m))
    z=minimize(fit_objective,x.ravel(),args=(target,B,L),jac=True,method='L-BFGS-B',
        options={'maxiter':effort,'ftol':1e-14,'gtol':1e-9})
    return z.x.reshape(L,m),s,correction,int(z.nit)

def physical(ph,s,correction,select,bits=0,area=0.,outside=0.):
    L,m=ph.shape;n=m//2;F=optics(m)[0]
    H=(F[None,:,:]*np.exp(1j*ph)[:,None,:])@F
    if bits:
        quant=max(np.max(abs(H.real)),np.max(abs(H.imag)))/(2**(bits-1)-1)
        H=(np.rint(H.real/quant)+1j*np.rint(H.imag/quant))*quant
    leaks=np.zeros(m);leaks[select]=1.
    if outside:
        for i in range(m):
            if i not in set(select):
                delta=min(abs(select-i))
                if delta<=3:leaks[i]=outside/delta
    pos=np.flatnonzero(leaks)
    X=np.eye(m,n,dtype=complex);pump=0.
    for h in H:
        pump+=np.sum(abs(np.r_[h[0,:],h[-1,1:]])**2)*np.pi**2
        K=(np.pi*(1+area))*leaks[pos,None]*h[pos,:]
        u,e,vt=np.linalg.svd(K,full_matrices=False)
        X+=vt.conj().T@((np.cos(e)-1)[:,None]*(vt@X))
    return X[:n]*s*np.exp(-1j*correction),float(pump*1000/(.032*.25*n*n))

def main():
    # The signed gradient uses the commutator of a programmable diagonal
    # generator and one native parity reflector; verify at a random point.
    w=dense(3,901)[0];T,_=unitary_target(w);B=parts(6,sets(6,'half_minus'))[1]
    rng=np.random.default_rng(921);p=rng.normal(size=6*5);v=rng.normal(size=len(p));e=1e-6
    _,g=fit_objective(p,T,B,5)
    np.testing.assert_allclose(g@v,(fit_objective(p+e*v,T,B,5)[0]-fit_objective(p-e*v,T,B,5)[0])/(2*e),rtol=4e-5)
    rows=[]
    for n in (4,8,12,16):
        m=2*n;ws=dense(n,261126)
        for mode in ('one','half','half_minus','irregular'):
            chosen=sets(m,mode);F,B,components=parts(m,chosen)
            for L in (m+2,2*m):
                pg=[compile_w(w,chosen,L,7254+n*43+j) for j,w in enumerate(ws)]
                stress={}
                for tag,bits,area,outside in [('ideal',0,0.,0.),('bits8',8,0.,0.),('area_3pct',0,.03,0.),('satellite_0.1',0,0.,.1),('joint',9,.02,.05)]:
                    (A,pump),(C,_)= [physical(ph,s,g,chosen,bits,area,outside) for ph,s,g,_ in pg]
                    stress[tag]=dict(single=relative(A,ws[0]),pair=relative(C@A,ws[1]@ws[0]))
                rows.append(dict(width=n,internal_data_modes=m,rank=len(chosen),selected_idler_rows=chosen.tolist(),subset_family=mode,
                   graph_components=components,depth=L,pump_teeth=2*m-1,useful_macs_per_main_transit=n*n/L,
                   fresh_pump_only_fj_mac=pump,stress=stress,iterations=[q[-1] for q in pg]))
        print(n,flush=True)
    d=dict(sequence=43,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='002/015/032',
       name="Program a rank-r reflection using r orthogonal Hankel rows in a single backconverting native traversal",
       construction="On M=2N internal modes, choose a cyclic symmetric unitary Hankel H=F D Fᵀ with M independent spectral phases and 2M−1 finite physical pump taps. Select r complete SFG idler rows inside the guide. The r rows are orthonormal, so coherent forward/back conversion at pi implements native R=I−2H†P_rH with no extraction of data amplitude, resetting those idlers only after the full return. Each h tap drives up to r mixing products. The electrical incident pump area is pi² times the norm of the repeated-wrap taps, between pi² and 2pi² independent of r. A full sequence of programmed block reflections acts on an isometric dilation of arbitrary W, and the first N original teeth are extracted at restored native scale.",
       hypothesis="With a connected column co-support graph, unrestricted products of these native reflections generate SU(M): in Fourier coordinates R=D†BD, B=F†(I−2P)F. Near identity, R(phi+epsilon e_j)R(phi) has generator i(R E_j R−E_j). Average over independently varied diagonal phases to isolate both quadratures of each off-diagonal generator when B[p,j]B[q,j]* differs from zero. Their connected-edge commutators give all traceless skew-Hermitian matrices. A contiguous half-band has B supported only on odd diagonals, so its column co-support splits by parity; contiguous half-minus-one has nonzero main and adjacent diagonals giving a connected graph. This is a proof of ideal unrestricted-depth controllability, not a fit guarantee at a chosen L.",
       falsifier="Compare low rank, the exactly disconnected half-band, connected half-minus-one, and a seeded irregular half-band. On every tested W use the true programmed H, SVD of its selected and parasitic rows, full cos(pi singular value) residual transfer and two independent dense cascades. Deliberately perturb global pump precision, pi rotation and three neighboring idler rows. Report graph components, finite-depth fit failures and source budget.",
       assumptions="One conditional spectrally selective guide and native return, various physically selected idler row sets, .032/pJ and 25% wall; price is fresh main pump only. Arbitrary W covered in a 2N-dimensional isometric lift and overall determinant phase trimmed. Noncontiguous/flat idler selectivity, broadband phase-matching, thermal fluctuations, finite pump backaction, actual gain and input/output code are unverified. Counterpart transpose channel as in 032 can in principle cancel pump backaction but carries extra costs beyond this row. Same-W pulse reuse requires validated timing and mode preservation.",rows=rows)
    (OUT/'proposal-043.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
