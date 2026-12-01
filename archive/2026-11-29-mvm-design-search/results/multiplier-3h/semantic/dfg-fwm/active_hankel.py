"""Native signed-real degenerate parametric Hankel products and finite shear dilations."""
from math import ceil
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from bs_modes import record,relative,BRIGHTNESS,PHOTON_FJ
from distribute import EU,RET


def native_target(w,dilate):
    m,n=w.shape
    if dilate:
        A=np.block([[w,np.eye(m)],[-np.eye(n),np.zeros((n,m))]])
        if np.linalg.slogdet(A)[0]<0:A[-1]*=-1
        s=np.linalg.svd(A,compute_uv=False);vac=np.sum(np.sinh(np.log(s))**2)
        assert abs(vac-np.linalg.norm(w)**2/2)<1e-8
        return A,np.ones(len(A)),vac
    assert m==n;s=np.ones(n);s[-1]=np.linalg.slogdet(w)[0]
    A=s[:,None]*w;sv=np.linalg.svd(A,compute_uv=False)
    return A,s,np.sum(np.sinh(np.log(sv))**2)


def gauges(n,D,flag,seed):
    return np.random.default_rng(seed).choice([-1.,1.],size=(D,n)) if flag else np.ones((D,n))


def evaluate(raw,a,sg,penalty,full=False):
    n=len(a);ix=np.add.outer(np.arange(n),np.arange(n));q=raw.reshape(len(sg),2*n-1);hs=q[:,ix]*sg[:,:,None]*sg[:,None,:]
    val,vec=np.linalg.eigh(hs);ex=np.exp(val);Z=(vec*ex[:,None,:])@vec.transpose(0,2,1)
    prefix=[np.eye(n)];
    for s in Z:prefix.append(s@prefix[-1])
    err=prefix[-1]-a
    if full:return Z,prefix,hs
    norm=np.linalg.norm(a)**2;cost=.5*np.linalg.norm(err)**2/norm+.5*penalty*np.sum(q*q)
    grad=np.empty_like(q);left=err/norm
    for k in range(len(Z)-1,-1,-1):
        vv=vec[k];l=val[k];e=ex[k];delta=l[:,None]-l[None,:];fre=np.empty_like(delta)
        np.divide(e[:,None]-e[None,:],delta,out=fre,where=abs(delta)>1e-8);fre[abs(delta)<=1e-8]=np.exp((l[:,None]+l[None,:])/2)[abs(delta)<=1e-8]
        M=left@prefix[k].T;hgrad=(vv@(fre*(vv.T@M@vv))@vv.T)*np.outer(sg[k],sg[k]);grad[k]=np.bincount(ix.ravel(),weights=hgrad.ravel(),minlength=2*n-1)
        left=Z[k].T@left
    return cost,(grad+penalty*q).ravel()


def compile(w,D,dilate,gauge,penalty,seed,nits=280):
    A,post,vac=native_target(w,dilate);n=len(A);sg=gauges(n,D,gauge,seed+83);rg=np.random.default_rng(seed+312)
    init=rg.normal(size=(D,2*n-1))*.10/np.sqrt(n);res=minimize(evaluate,init.ravel(),args=(A,sg,penalty),jac=True,method='L-BFGS-B',bounds=[(-1.9,1.9)]*init.size,options={'maxiter':nits,'ftol':1e-13,'gtol':1e-9,'maxls':30,'maxcor':12})
    fitted=res.x.reshape(D,2*n-1);Z,pre,hs=evaluate(res.x,A,sg,penalty,True)
    return dict(W=w,A=A,sg=sg,post=post,fit=fitted,Z=Z,pre=pre,hs=hs,vac=vac,iterations=res.nit,
              operator=relative(pre[-1],A),public=relative((post[:,None]*pre[-1])[:w.shape[0],:w.shape[1]],w))


def propagate(z,x,Q,P,eta,nsp):
    m,n=z['W'].shape;N=len(z['A']);len0=n;X=np.pad(x,((0,0),(0,N-n)));vQ=np.eye(N)/4;vP=vQ.copy();vQ[:n,:n]=Q;vP[:n,:n]=P
    peak=np.max(abs(X));base=EU;extra=(1/eta-1)*nsp/2;amp=0.;pump_added=0.;maxjump=0.
    for Z in z['Z']:
        old=X;X=X@Z.T;Y=np.linalg.inv(Z).T
        vQ=Z@vQ@Z.T;vP=Y@vP@Y.T;vQ+=extra*np.eye(N);vP+=extra*np.eye(N)
        jump=base*(np.sum(X**2,axis=1)-np.sum(old**2,axis=1));pump_added+=np.mean(np.maximum(jump,0));maxjump=max(maxjump,max(jump))
        amp+=base*(1-eta)*np.mean(np.sum(X**2,axis=1))/.121;peak=max(peak,np.max(abs(X)))
    p=z['post'];return X[:,:m]*p[:m],vQ[:m,:m]*np.outer(p[:m],p[:m]),vP[:m,:m]*np.outer(p[:m],p[:m]),dict(
           max_native_internal_coordinate=float(peak),pump_energy_into_bright_mean_positive_pj=pump_added,max_bright_single_step_needed_pj=maxjump,
           conventional_regenerative_amp_elec_pj=amp,output_vac_photons_actual=float(np.trace(vQ+vP)-N/2))


def test(n,m,D,dilate,sign,reg,kind,seed):
    rg=np.random.default_rng(seed);rand=lambda a,b:rg.normal(size=(a,b));w=rand(m,n);v=rand(n,m)
    if kind=='singular':w[-1]=w[0];v[-1]=v[0]
    if kind=='orthogonal':w,_=np.linalg.qr(w);v,_=np.linalg.qr(v)
    w/=np.linalg.norm(w,axis=1)[:,None];v/=np.linalg.norm(v,axis=1)[:,None]
    assert dilate or n==m
    a=compile(w,D,dilate,sign,reg,seed);d=compile(v,D,dilate,sign,reg,seed+297)
    x=rg.uniform(-1,1,(7,n));x[-1]=1.;x/=np.maximum.reduce([np.ones(len(x)),*(np.max(abs(t),axis=1) for t in (x,x@w.T,x@w.T@v.T))])[:,None]
    T=10**(-.5/10);Q=np.eye(n)/4;y,Q,P,r=propagate(a,x,Q,Q,T,1.58);z,Q,P,s=propagate(d,y,Q,P,T,1.58);truth=x@w.T@v.T
    coeff=sum(np.sum(c['fit']**2) for c in (a,d));cost=1000/(2*n*m);est=[]
    for g in (.179,.5,1.,2.):
        bare=coeff/g**2;maxE=max(np.max(np.sum(c['fit']**2,axis=1))/g**2 for c in (a,d));noise=np.trace(Q).real/BRIGHTNESS
        for life in (1,17):
            fw=(1+(life-1)*(1-RET))/life;added=r['pump_energy_into_bright_mean_positive_pj']+s['pump_energy_into_bright_mean_positive_pj']
            est.append(dict(g_per_sqrtpj=g,life=life,drive_and_amp_floor_fj_mac=(fw*bare/.25+r['conventional_regenerative_amp_elec_pj']+s['conventional_regenerative_amp_elec_pj'])*cost,
               independently_bright_extraction_floor_fj_mac=added/.25*cost,max_single_guide_mean_mw=maxE/.04,output_noise_native_rms=float(np.sqrt(noise/n))))
    return dict(n=n,m=m,physical_data_width=len(a['A']),depth=D,dilate=dilate,random_diagonal_signs=sign,regularization=reg,target=kind,
         first_basis=a['public'],second_basis=d['public'],full_dilation_first=a['operator'],full_dilation_second=d['operator'],
         pair_basis=relative((d['post'][:,None]*d['pre'][-1])[:n,:m]@(a['post'][:,None]*a['pre'][-1])[:m,:n],v@w),independent_columns=relative(z,truth),
         max_public_truth=float(max(np.max(abs(t)) for t in (x,x@w.T,truth))),ideal_min_vacuum_photons_per_matrix_if_lossless=[float(a['vac']),float(d['vac'])],
         max_tone_squeeze_per_visit=max(np.max(abs(a['fit'])),np.max(abs(d['fit']))),sum_program_squeeze_norms_squared=float(coeff),
         source_width=2*len(a['A'])-1,pump_span_thz=(2*len(a['A'])-2)*.025,
         raw_first_order_signal_width_without_resonant_isolation=3*len(a['A'])-2,visits_per_matrix=D,
         useful_mac_per_visit=n*m/D,first=r,second=s,cost=est,iterations=[a['iterations'],d['iterations']])


def main():
    rows=[]
    for n,m,dil,kind in ((3,3,False,'orthogonal'),(4,4,False,'dense'),(6,6,False,'orthogonal'),(8,8,False,'dense'),(3,4,True,'dense'),(4,4,True,'singular'),(5,6,True,'dense')):
        N=n+m if dil else n
        for mult,g,reg in ((.6,False,2e-6),(1.,False,2e-6),(1.,True,2e-6),(1.65,True,2e-6),(1.65,True,3e-4)):
            rows.append(test(n,m,max(2,ceil(mult*N)),dil,g,reg,kind,971))
    record(36,parent=[8,20],name='Native degenerate DFG real-quadrature Hankel exponentials with exact arbitrary rectangular real-matrix dilation',
      hypothesis='A degenerate multimode parametric converter uses both a_j and a_k on native teeth, with pump coefficient p[j+k]. A real symmetric Hankel H maps signed real quadratures by exp(H) and their conjugate quadratures by exp(−H), providing active gain and keeping carrier, order and spatial mode across visits. Unlike an isolated conjugating stage, this deliberately uses the native signed-real port and a native seed.',
      construction='Products of native Hankel exponentials reach GL⁺(N,R) in the continuous ideal model. Let J_s have ones along antidiagonal s. J_0=E_00; [E_00,J_j]=E_0j−E_j0 and a second bracket with E_00 gives the symmetric partners. Bracketing E_i0 with E_0j gives all E_ij and all diagonal differences, hence gl_N. The connected group generated by the signed generators is GL⁺. A native sign flip handles negative determinant. For arbitrary rectangular or singular W, take A=[[W,I_m],[-I_n,0]] of width n+m, flipping one unused output sign if required to make determinant positive. Launch [x;vacuum], read first m native teeth, discard remaining n. The parameter A is invertible for every W; conjugate quadratures transform by A^(−T). Its lossless spontaneous photons sum sinh²(log σ_i(A))=||W||_F²/2, finite even for singular W. Linear algebra bandwidth is 2N−1 unique pump teeth per visit. Exact reachable-word length is unknown; finite numerical programs are reported at their actual fit.',
      falsifier='Fit native exp(H) using analytic Frechet gradients and either bare pumps or additional fixed diagonal π masks. Test two independent matrices, rectangular/rank-deficient dilations, and complete basis residuals. Propagate squeezed vacuum separately in real and conjugate quadratures through actual programmed factors, including loss vacuum and a 5dB-NF conventional amplifier which restores .5dB after each visit. Intermediate coherent overrange, squeezing, number of visits, per-visit optical power and useful native MACs are explicit. Bright positive energy extraction from the pump and cold control drive are separately given as floors, not added when the same energy can supply both.',
      constraints='Requires isolated native frequency resonances and broadly programmable sum-frequency pump phasematching; outside modes b_i for i outside 0..N−1 can invalidate the finite Hankel generator. Multi-frequency OPO experiments demonstrate related squeezing graphs, not this arbitrary 25GHz, bright, pulsed MVM. Drive coefficient sensitivities 0.179/0.5/1/2 per sqrt(pJ) are not measured for this device. Only signed real native coordinates are reconstructed; arbitrary complex input cannot use one quadrature unmodified. Both weight compilation and source return distortions remain unpriced. This record is undepleted; exact bright dynamics and wide outside bands are separately falsifiable.',sources=['https://arxiv.org/abs/0804.4468','https://arxiv.org/abs/0710.4980','https://arxiv.org/abs/1401.4867'],tested=rows)
if __name__=='__main__':main()
