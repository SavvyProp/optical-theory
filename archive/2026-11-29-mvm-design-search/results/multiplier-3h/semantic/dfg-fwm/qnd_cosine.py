"""Equal, conjugated QND controls from one real-time optical weight comb.
The reversed QND gate converts an arbitrary rectified-time weight (signed real
field) into the two desired fields, with a genuinely invariant monochromatic
reference, and can recombine their useful return quadrature afterward.
"""
from math import sqrt,pi,ceil,log2
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize_scalar
from qnd_pair import UB,ETA_A,ETA_B,RATIO,EU
from qnd_forest import codes,index_groups
from qnd_boundaries import integrate
from residue_time import data
from bs_modes import record,relative


@lru_cache(128)
def matrix(n,m,group,A0):
    cols=tuple(group);Dmax=m+A0+n-1;A=np.zeros((m*len(cols),Dmax+1));j=0
    for col in cols:
        for r in range(1,m+1):
            x=abs(r-A0-col);y=r+A0+col;A[j,x]+=1.;A[j,y]+=1.;j+=1
    wt=np.sqrt(np.r_[1.,np.full(Dmax,2.)]);sv=np.linalg.svd(A/wt,compute_uv=False);inv=np.linalg.pinv(A/wt)/wt[:,None]
    assert np.min(sv)>1e-10
    return A,inv,sv


def compile(w,method,sign):
    m,n=w.shape;paired=method=='offset_pairs';A0=m if paired else 0;groups=index_groups(n,'far') if paired else [[j] for j in range(n)]
    C=codes(len(groups),'walsh');L=len(C);Dmax=m+A0+n-1;D=2**ceil(log2(8*(2*Dmax+n+A0)));a=np.zeros((len(groups),Dmax+1));mask=np.zeros((L,n));sv=1
    for k,grp in enumerate(groups):
        H,Q,s=matrix(n,m,tuple(grp),A0);y=np.concatenate([w[:,j]*(1 if i==0 else sign) for i,j in enumerate(grp)]);a[k]=Q@y;sv=min(sv,min(s))
        assert np.linalg.norm(H@a[k]-y)<1e-9
        for i,j in enumerate(grp):mask[:,j]=C[:,k]*(1 if i==0 else sign)
    pos=np.linalg.pinv(C.T)@a;sp=np.zeros((L,D),complex);sp[:,:Dmax+1]=pos;sp[:,-Dmax:]=pos[:,1:][:,::-1];P=np.fft.ifft(sp,axis=1)*D
    assert np.max(abs(P.imag))<1e-10
    return dict(w=w,n=n,m=m,A0=A0,D=D,L=L,P=P.real,mask=mask,maxfreq=Dmax,min_sv=float(sv),Psum=float(np.sum(np.mean(abs(P)**2,axis=1))))


def theta(raw_mean,gr,ref_factor,life,linear_ret,maxuse):
    # Fresh source preparation per visit or recycled command through a true
    # uncompute visit. Use the maximal ideal matched return as a controller
    # setting, then charge the exact field below.
    w=(1+(maxuse*life-1)*(1-linear_ret))/(maxuse*life)
    def cost(t):return 2*raw_mean*w/np.sin(t)**2+ref_factor*t*t/(2*RATIO*gr*gr)
    return float(minimize_scalar(cost,bounds=(.025,pi/2),method='bounded').x)


def run_stage(w,X,K,g,G,method,gr,read_gamma,life,policy,style):
    m,n=w.shape;zs=[compile(w,method,1),compile(w,method,-1)];L=zs[0]['L'];D=zs[0]['D'];a0=zs[0]['A0'];R=.99*10**(-1.1/10);refR=R;P=[z['P']/(g*sqrt(G*ETA_A*ETA_B*K)) for z in zs];P2=[np.mean(p*p,axis=1) for p in P]
    # Convert initial W and use its inverse on actual returned pumps in the
    # uncompute mode. Per-vector simulation below operates one physical head
    # per (code, sign) and a standalone vector, not an assumed distortion reset.
    Smean=np.mean(P2);usage=max(1,K//(2 if method=='offset_pairs' else 1));dual=policy in ('uncompute','ideal_projection');nth=(2 if dual else 1)*((min(8,K*L)+(K*L-min(8,K*L))*(1-refR))/(K*L))
    angle=theta(Smean,gr,nth,life if dual else 1,R,usage if dual else 1);sn=np.sin(angle);co=np.cos(angle);refE=angle*angle/(2*RATIO*gr*gr);base=X*sqrt(UB*ETA_A)
    states={};cold=top=lost=0.;peak=0.;Cmean=[];modes=[];B=np.zeros((len(X),D));ideal=B.copy();prop=0.;tic=0;chi=10**(-(.2+.3/sqrt(K))/10)
    for cl in range(K):
        side=(cl%2 if method=='offset_pairs' else 0);z=zs[side];seq=np.arange(L) if cl%2==0 else np.arange(L)[::-1];
        for k in seq:
            p=P[side][k];E=P2[side][k];want=-sqrt(2)*p/sn;win=np.broadcast_to(want,B.shape)
            if dual and (side,k) in states:
                old=states[(side,k)];proj=np.mean(old*want,axis=1)/np.mean(want*want);modes.append(np.mean(proj**2))
                if policy=='ideal_projection':old=proj[:,None]*want;mult=proj[:,None]
                else:mult=1.
                J=(1-R*mult)/sqrt(1-R);win=R*old+sqrt(1-R)*J*want;top+=np.mean(J*J)*np.mean(want*want)
            else:cold+=np.mean(want*want)
            s=-win*sn/sqrt(2);bypass=win*co;peak=max(peak,float((refE+np.mean(win*win))/.04))
            a=np.fft.ifft(base*z['mask'][k],n=D,axis=1)*D*np.exp(2j*pi*a0*np.arange(D)/D);mag=abs(a);ph=np.divide(a.conj(),mag,out=np.zeros_like(a),where=mag>1e-13)
            uu=sqrt(2)*g*mag/sqrt(K);r=np.cos(uu);j=np.sin(uu);q=np.real(s*np.conj(ph));b0=B;B=r*b0+sqrt(2)*q*j
            pafter=s+ph*(q*(r-1)-b0*j/sqrt(2));ideal+=2*g/sqrt(K)*np.real(p*a)
            if dual:
                # A real bypass seed plus a conjugate pump pair preserve the
                # native monochromatic catalyst in both forward and reverse.
                wret=bypass*co-sqrt(2)*pafter.real*sn;states[(side,k)]=wret
                lost+=np.mean((bypass*sn+sqrt(2)*pafter.real*co)**2+2*pafter.imag**2)
            tic+=1
            if tic<K*L:prop+=(1-chi)*(EU*np.mean(np.sum(abs(X)**2,axis=1))+np.mean(B*B))/.121
    refcharge=(2 if dual else 1)*refE*(min(8,tic)+(tic-min(8,tic))*(1-refR));raw=np.fft.fft(B,axis=1)/D;Ylin=np.fft.fft(ideal,axis=1)[:,1:m+1]/D*sqrt(G*ETA_B/UB)
    if np.max(abs(X.imag))<1e-9:assert relative(Ylin,X@w.T)<1e-9
    read=np.zeros_like(raw);read[:,1:m+1]=raw[:,1:m+1];enter=np.fft.ifft(read,axis=1)*D;rq=pi/(2*read_gamma);_,out,qq=integrate(enter,np.full(D,rq),read_gamma,'read')
    dose=g*g*L*np.sum(abs(base)**2,axis=1);corr=dose/(-np.expm1(-dose));Y=np.fft.fft(out,axis=1)[:,1:m+1]/D*sqrt(G*ETA_B/UB)*corr[:,None]
    readE=(RATIO-1)/RATIO*rq*rq*(1-refR);amp=EU*np.mean((1-1/(G*corr*corr))*np.sum(abs(Y)**2,axis=1))/.121
    cost=(cold+top+refcharge+readE)/.25+prop+amp
    return Y,dict(native_width=n,visits=tic,core_visits=tic,additional_preparer_visits=tic*(2 if dual else 1),extra_readout_visits=1,
       weak_real_coded_handoff=relative(Ylin,X@w.T),real_mask_optimal_prep_angle_rad=angle,one_stored_mono_reference_physical_pj=refE,
       prep_mono_charge_per_vector_delivered_pj=refcharge,command_startup_pj=cold,command_topup_pj=top,dumped_dual_pump_quadrature_pj=lost,
       min_returned_command_mode_fraction=min(modes,default=1.),max_preparer_mean_mw=peak,command_physical_teeth=2*z['maxfreq']+1,
       internally_generated_dual_band_teeth=2*(2*z['maxfreq']+1),raw_both_sign_first_mix_span_thz=2*(z['maxfreq']+a0+n-1)*.025,
       primary_pump_sum_norm2=z['Psum'],final_native_converter_warm_pj=readE,read_converter_physical_mean_mw=(RATIO-1)/RATIO*rq*rq/.04,
       actual_single_vector_all_electrical_pj=cost,terminal_gain_db=float(10*np.log10(G*max(corr)**2)))


def test(n,K,method,gr,gread,policy,case):
    w,v,x=data(n,n,1,case);x=x.real;g=.179;G=16.;y,r=run_stage(w,x,K,g,G,method,gr,gread,1,policy,'palindrome');z,s=run_stage(v,y,K,g,G,method,gr,gread,1,policy,'palindrome');truth=x@w.T@v.T
    return dict(n=n,K=K,method=method,preparer_gamma=gr,read_gamma=gread,policy=policy,case=case,ordinary=relative(z[:-1],truth[:-1]),
                bounded=relative(z[-1],truth[-1]),fresh_matrix_one_column_partial_fj_mac=1000*(r['actual_single_vector_all_electrical_pj']+s['actual_single_vector_all_electrical_pj'])/(2*n*n),first=r,second=s)


def main():
    rows=[]
    for n,K in ((16,2),(32,2),(64,4)):
        for method in ('single','offset_pairs'):
            for case in ('dense','ones'):
                for gr,r,pol in ((.179,.179,'fresh'),(.5,.5,'fresh'),(1.,1.,'fresh'),(2.,1.,'fresh'),(1.,1.,'uncompute'),(1.,1.,'ideal_projection')):
                    rows.append(test(n,K,method,gr,r,pol,case))
    record(44,parent=[37,42,43],name='Reciprocal QND weight preparer from one real-time optical comb, with optional coherent uncomputation to one storage band',
      construction='Reuse the balanced SFG/DFG QND physics in reverse. Inject a single spectrally Hermitian signed weight comb w(t) on the middle/read carrier, vacuum on both program carriers, and one stationary mono field q on the native-data carrier. Exact equations give w_out=w_in cos(theta), S_out=D_out*=-w_in sin(theta)/sqrt(2) with theta=sqrt(2)g_ref |q| up to fixed phases. The reference q is unchanged for arbitrary bright w because uphill and downhill pump photon exchange cancels locally. At pi/2 all command photons are distributed between the two different output carriers. Optimize theta for nonzero return loss and W energy. Optional inverse pass combines the actual complex conjugate controls recovered from the main core with residual bypass w cos(theta). The stored middle-band waveform returns real; its data-dependent distortion and fixed or projected coherent reinjection across K are explicitly propagated.',
      hypothesis='The costly conjugating OPA of 042 is avoidable when the weight-side encoding is chosen to give real retarded-time waveforms. For single-column controls, W_ij=c_|r−j|+c_(r+j) on nonnegative cosine coefficients. The larger endpoint uniquely identifies r, so the directed edges form a forest for j>0, while j=0 simply sets 2c_r. A finite independent ± phase code isolates every input column. For paired columns offset the logical data frequencies by m relative to the chosen native catalyst so p_j=m+j is greater than or equal to all r, and the pair-reflection forest of 043 survives the cosine folding. Count the much wider active bands. The native data remains on its original physical public frequencies; the read and control carriers must be chosen to realize that relative offset.',
      falsifier='Numerically verify every single/pair spectral linear equation and propagate native complex residuals across two nonlinear modules, a true loaded native frequency translator and optional uncomputation with realistic finite coherent storage. Charge the actual raw W comb, warmed or cold-started reference heads and terminal optical pump, and both data/accumulator boosts. Compare single and half mask counts, .179–2/sqrt(pJ) catalyst slopes and fresh/uncomputed masks. The reciprocal reference consumes zero guide photons only under symmetry; wall power to refill its physical loss remains per use.',
      constraints='Incoming W waveform uses a deliberately Hermitian weight format and the archived data port remains signed-real. Raw unconstrained one-sided W spectra require a separate format compiler; no claim of free optical conjugation on arbitrary quantum data. Two separate QPM overlap products must match in both preparer and core. Static native-to-program carrier offsets, two loop boundary selectors and the intermediate middle-band W memory need active phase matching and routing. More frequency slots may invalidate the 6.5THz and tooth cap even at a good arithmetic fit. Preparer and main cannot be counted as one simultaneous traversal; the program is generated before the core. Bright quantum fluctuations, splitter/clock DC, finite precursor dispersion and regenerated passbands remain unpriced.',tested=rows)
if __name__=='__main__':main()
