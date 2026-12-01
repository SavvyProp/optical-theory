"""Two independently programmable real matrix columns per mirrored pump mask.
The paired-column inverse uses edge sums on a forest of integer reflections.
"""
from math import pi,sqrt,ceil,log2
from collections import defaultdict
import numpy as np
from scipy.linalg import hadamard
from qnd_pair import UB,ETA_A,ETA_B,EU
from residue_time import data
from bs_modes import relative,record


def index_groups(n,pair):
    h=ceil(n/2)
    if pair=='far':return [[j]+([j+h] if j+h<n else []) for j in range(h)]
    return [[j]+([j+1] if j+1<n else []) for j in range(0,n,2)]


def forest(rows,group,sgn,omit=frozenset()):
    m,n=rows.shape;adj=defaultdict(list);vtx={};cnt=0;longest=0
    for z,j in enumerate(group):
        for i in range(m):
            r=i+1;u=r-j;v=-r-j;w=rows[i,j]*sgn[z];adj[u].append((v,w));adj[v].append((u,w))
    assert all(len(x)<=2 for x in adj.values());seen=set()
    for u in adj:
        if u in seen:continue
        todo=[u];seen.add(u);sign={u:1};bias={u:0.};nodes=[]
        while todo:
            a=todo.pop();nodes.append(a)
            for v,y in adj[a]:
                if v not in seen:todo.append(v);seen.add(v);sign[v]=-sign[a];bias[v]=y-bias[a]
        roots=[v for v in nodes if v in omit];assert len(roots)<=1
        t=-bias[roots[0]]/sign[roots[0]] if roots else -sum(sign[v]*bias[v] for v in nodes)/len(nodes)
        for v in nodes:vtx[v]=bias[v]+sign[v]*t
        cnt+=1;longest=max(longest,len(nodes)-1)
    assert len(adj)-cnt==m*len(group)
    for a,nei in adj.items():
        for v,y in nei:assert abs(vtx[a]+vtx[v]-y)<5e-10
    return vtx,longest


def codes(q,mode):
    if mode=='walsh':return hadamard(2**ceil(log2(q)))[:,:q].astype(float)
    if q==1:return np.ones((1,1))
    rg=np.random.default_rng(812+q);best=None
    for i in range(128):
        x=rg.choice([-1.,1.],(q,q));c=np.linalg.cond(x)
        if best is None or c<best[0]:best=(c,x)
    return best[1]


def compile(w,pair,relative_sign,mode,padding=None):
    m,n=w.shape;D=2**ceil(log2(8*(m+n+4)));idx=index_groups(n,pair);q=len(idx);U=set(range(-m-n+1,m+1));omit=set()
    if padding is not None:
        assert n==m and n%2==0 and pair=='far';h=n//2;omit={d for d in U if d < -3*h-padding or d >= h+padding}
    C=codes(q,mode);L=len(C);vc=np.zeros((q,D));xa=np.zeros((L,n));paths=[]
    for g,col in enumerate(idx):
        h,le=forest(w,col,[1,relative_sign],omit);paths.append(le)
        for d,val in h.items():vc[g,d%D]=val
        for a,j in enumerate(col):xa[:,j]=C[:,g]*(1 if a==0 else relative_sign)
    spec=np.linalg.pinv(C.T)@vc;P=np.fft.ifft(spec,axis=1)*D
    mat=np.zeros((m,n));j=np.arange(n)
    for i in range(m):mat[i]=np.sum(xa*(spec[:,(1+i-j)%D]+spec[:,(-1-i-j)%D]),axis=0)
    assert relative(mat,w)<1e-11
    return dict(P=P,n=n,m=m,code=xa,D=D,visits=L,basis=relative(mat,w),source=2*len(U-omit),max_path=max(paths),
       condition_core=float(np.linalg.cond(C)),code_orth=relative(C.T@C,L*np.eye(q)),pump_program_total_norm2=float(np.sum(spec**2)),
       bandwidth_thz=2*max(abs(min(U-omit)),abs(max(U-omit)+n-1))*.025)


def stage(w,x,K,g,G,pair,alt,mode,correction,life,loss,style,padding=None):
    m,n=w.shape;z0=compile(w,pair,1,mode,padding);z1=compile(w,pair,-1,mode,padding);D=z0['D'];L=z0['visits'];B=np.zeros((len(x),D));yp=B.copy();raw=x*sqrt(UB*ETA_A)
    lookup=[]
    for z in (z0,z1):
        A=np.fft.ifft(raw[:,None,:]*z['code'][None,:,:],n=D,axis=2)*D;mag=abs(A);ph=np.divide(np.conj(A),mag,out=np.zeros_like(A),where=mag>1e-13)
        pp=z['P']/(g*sqrt(G*ETA_A*ETA_B*K));pE=np.mean(abs(pp)**2,axis=1)
        lookup.append((A,ph,np.cos(sqrt(2)*g*mag/sqrt(K)),np.sin(sqrt(2)*g*mag/sqrt(K)),pp,pE))
    delta=g*g*sum(np.sum(abs(lookup[(i%2 if alt else 0)][0])**2,axis=1) for i in range(K))/K
    scalar=g*g*L*np.sum(abs(raw)**2,axis=1);corr=np.ones((len(x),1));ts=1-10**(-loss/10)
    if correction=='scalar':corr=np.divide(scalar,-np.expm1(-scalar),out=np.ones_like(scalar),where=scalar>1e-15)[:,None]
    if correction=='waveform':corr=np.divide(delta,-np.expm1(-delta),out=np.ones_like(delta),where=delta>1e-15)
    prop=0.;inv=0.;qmode=np.zeros((2,L));nv=np.zeros((2,L));fresh=0.;pk=0.;returnT=.99*10**(-(.8+.3/sqrt(K))/10);seq=np.arange(L)
    for cc in range(K):
        q=cc%2 if alt else 0;A,ph,co,sn,pp,pE=lookup[q]
        if style=='palindrome':ss=seq if cc%2==0 else seq[::-1]
        else:ss=np.random.default_rng(783+cc).permutation(L)
        for s,k in enumerate(ss):
            C=np.real(pp[k]*np.conj(ph[:,k]));old=B;B=old*co[:,k]+sqrt(2)*C*sn[:,k];yp+=2*g/sqrt(K)*np.real(pp[k]*A[:,k]);out=pp[k]+ph[:,k]*(C*(co[:,k]-1)-old*sn[:,k]/sqrt(2))
            E=pE[k];inv=max(inv,float(np.max(abs(2*(E-np.mean(abs(out)**2,axis=1))-(np.mean(B*B,axis=1)-np.mean(old*old,axis=1)))))/(1+2*E+np.max(np.mean(old*old,axis=1))))
            proj=np.mean(out*np.conj(pp[k]),axis=1)/max(E,1e-20);qmode[q,k]+=np.mean(np.minimum(1,abs(proj)**2));nv[q,k]+=1;fresh+=2*E;pk=max(pk,2*E/.04)
            if cc*L+s<K*L-1:prop+=ts*(EU*np.mean(np.sum(abs(x)**2,axis=1))+np.mean(B*B))/.121
    nominal=np.fft.fft(yp,axis=1)[:,1:m+1]/D*sqrt(G*ETA_B/UB)
    assert relative(nominal,x.real@w.T)<1e-10 if np.max(abs(x.imag))<1e-10 else True
    Y=np.fft.fft(B*corr,axis=1)[:,1:m+1]/D*sqrt(G*ETA_B/UB);charge=0.
    for q in range(2):
        A,ph,co,sn,P,E=lookup[q];used=nv[q]>0
        charge+=2*np.sum(E[used]*(1+(nv[q,used]*life-1)*(1-returnT*qmode[q,used]/nv[q,used])))/life
    if correction=='waveform':
        # A time-dependent correcting amplifier acts on the entire read band
        # before filtering; its added coherent energy is extra to the scalar postboost.
        prop+=np.mean(B*B*(corr*corr-1))/.121
        last=1-1/G
    else:last=1-1/(G*corr[:,0]**2)
    final=EU*np.mean(last*np.sum(abs(Y)**2,axis=1))/.121
    return Y,dict(basis_error=z0['basis'],visits=K*L,shaped_source_addresses=z0['source'],max_forest_edges=z0['max_path'],
       total_cost_pj=charge/.25+prop+final,all_fresh_each_visit_pj=fresh/.25+prop+final,weak_nominal_vs_real_target=relative(nominal,x@w.T),
       actual_dose_nonuniformity=float(np.max(np.std(delta,axis=1)/np.maximum(scalar,1e-15))),source_program_norm_squared=z0['pump_program_total_norm2'],
       code_condition=z0['condition_core'],input_code_orth_error=z0['code_orth'],pump_return_weight_energy_pj=charge,amp_elec_pj=prop+final,
       largest_single_boost_db=float(10*np.log10(max(G,float(np.max(corr)**2)) if correction=='waveform' else G*float(np.max(corr)**2))),
       peak_weight_pump_mean_mw=pk,invariant=inv,first_raw_span_thz=z0['bandwidth_thz'],raw_mask_visits=L)


def run(n,m,K,pair,alt,mode,corr,case,life,g=.179,G=16.,style='palindrome'):
    w,v,x=data(n,m,1,case);x=x.real;loss=.2+.3/sqrt(K);args=(K,g,G,pair,alt,mode,corr,life,loss,style)
    y,r=stage(w,x,*args);z,s=stage(v,y,*args);truth=x@w.T@v.T;f=1000/(2*n*m)
    return dict(n=n,m=m,K=K,pair=pair,alternate=alt,phase_code=mode,correction=corr,case=case,life=life,g=g,G=G,order=style,
       ordinary=relative(z[:-1],truth[:-1]),stress=relative(z[-1],truth[-1]),max_native_imag=float(np.max(abs(z.imag))),
       complete_emitted_y_passed_to_second=True,partial_fj_mac=(r['total_cost_pj']+s['total_cost_pj'])*f,
       all_fresh_partial_fj_mac=(r['all_fresh_each_visit_pj']+s['all_fresh_each_visit_pj'])*f,first=r,second=s)


def main():
    rows=[]
    for n,m in ((16,16),(23,31),(32,32),(64,64)):
        for ca in (('dense','ones') if n==m else ('dense',)):
            for K in (1,2,4,8):
                for p,alt,mode,corr,lif in [('far',False,'walsh','scalar',17),('far',True,'walsh','scalar',1),('far',True,'walsh','scalar',17),
                   ('far',False,'walsh','waveform',17),('near',True,'walsh','scalar',17)]+([('far',True,'minimal','scalar',17)] if n!=m else []):
                    rows.append(run(n,m,K,p,alt,mode,corr,ca,lif))
    record(43,parent=[38,39],name='Exact paired-column graph representation of signed dense matrices with half as many full-band mirror-QND masks',
       construction='Group input columns j,j′ and give both the same ±1 optical spectral phase code. Distinct pairs get independent Walsh columns over L visits (L=n/2 for power-of-two native width). For a fixed pair let c_d be its effective real pump spectrum after code inversion. The two matrix columns obey W_ij=c_(r−j)+c_(−r−j), r=i+1, and the same for j′ with an optional sign. View every desired value as an edge sum on integer pump-address vertices. Each input j is a matching under reflection d↦−2j−d. A cycle for two distinct j would repeatedly translate d by nonzero 2(j−j′), hence none exists on the finite integer line. Every component is a path, and alternating its desired edge sums gives one solution plus one free vertex value. Choose that value to minimize squared pump norm. Thus two arbitrary REAL columns are independently realized per effective real spectrum, including all m rows, without per-coordinate quadrature receivers. Choose j′=j+ceil(n/2) to shorten unweighted paths. A singleton handles odd widths. Walsh padding or a searched invertible ±1 code handles arbitrary pair counts. All basis maps verified exactly.',
       hypothesis='Both the positive and mirrored negative SFG/DFG cross terms are useful degrees of freedom, beyond the earlier one-sided DFT sum. Half as many matrix masks can reduce physical loop loss/visits. Unchanged signs within a pair prevent universal uniform dose at L<n; for constant pair gap h, Walsh coding leaves only one intensity harmonic proportional to Σ_j x_(j+h) x_j*. Alternating the second column sign across complete subcycles cancels it identically once equally many ± cycles are present, preserving the scalar full-norm correction in the rapid limit. An optional time-dependent gain based on the dose waveform is separately tested and charged for added optical energy.',
       falsifier='Solve every graph analytically, prove |edges|=|vertices|−components and independently reassemble complete dense matrix. Compare adjacent and separated column pairs, Walsh and minimal signed codes, and alternate pair sign schedules with exact finite-pump rotations and the complete complex output of one matrix handed to the next. Test random bounded real inputs and carefully bounded all-ones targets; remaining imaginary leakage from strong loading is retained in stage two. Count two distinct control bands, each spanning about 2m+n teeth, all nonlinear visits, whole raw accumulator regeneration and finite gain headroom.',
       constraints='Unlike one-sided 038, this exact weak identity is for signed real W and signed real native data, although any quadrature error from an upstream actual stage remains and is propagated. N64 uses 384 shaped teeth plus fixed controls; wide rectangular cases can require additional pump bandwidth. Both low/high programs arise from the conjugating mirror; costs in 042. Nonlinear gain, real-time waveform compensation, unknown per-tooth ± phase-bank implementation, pump storage mode resetting, driver bias, quantum noise, phase matching and hardware timing are still conditional. Mathematical finite-width factorization does not imply a complete below-target device.',tested=rows)
if __name__=='__main__':main()
