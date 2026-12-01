"""Joint calibration of finite polyphase FWM masks on measured time inputs.
Each column of F[j,r,t] is the field in optical stripe r from native basis j.
The physical device maps F to selected coarse idlers through the same nonlinear
sinusoidal depletion conversion used by the other Bragg-only models.
"""
from math import ceil,sqrt,pi,log2
from functools import lru_cache
import numpy as np
from residue_time import data,apply
from residue_gates import slices,model
from flat_envelope import sine,arcsine
from bs_modes import relative,record,BRIGHTNESS
from distribute import EU


def pars(level):
    tab={'ideal':(0.,0.,0.,0.),'crossover':(2.,0.,0.,0.),'envelope':(0.,2.,0.,0.),'delay':(0.,0.,0.,.1),'joint':(2.,2.,.05,.1)}
    a,b,c,d=tab[level];return dict(gate_ps=a,env_ps=b,phase_sd=c,delay_ps=d,seed=498)


@lru_cache(32)
def maps(n,b,nr,L,guard,cal):
    K=ceil(n/L);cap=K*b+ceil(guard/L);D=2**int(ceil(np.log2(max(128,8*cap))));f=slices(np.eye(n,dtype=complex),L,D,**pars(cal));hat=np.fft.fft(f,axis=2)/D
    idx=np.arange(-((cap-K*b)//2),cap-(cap-K*b)//2)%D;target=K-1+K*np.arange(nr);A=np.empty((nr,n,L,cap),complex)
    for o,t in enumerate(target): A[o]=hat[:,:,(t-idx)%D]
    mat=A.reshape(nr*n,L*cap);u,s,vt=np.linalg.svd(mat,full_matrices=False);inv=(vt.conj().T/s)@u.conj().T
    ev=np.exp(-2j*pi*np.outer(target,np.arange(D))/D)
    # The linear map and adjoint contain exactly the out-of-stripe basis fields,
    # not a truncation to K FWM signal teeth.
    op=(ev[:,None,None,:]*f[None,:,:,:]).reshape(nr*n,L*D)
    return f,D,idx,op,inv,float(min(s)),float(max(s))


def compile(rows,b,L,k,guard,cal,iters):
    nr,n=rows.shape;K=ceil(n/L);f,D,idx,op,inv,smin,smax=maps(n,b,nr,L,guard,cal);lam=k*sqrt(nr/L);rhs=(rows/lam).ravel();h=np.zeros((L,D),complex)
    h[:,idx]=(inv@rhs).reshape(L,len(idx));ht=np.fft.ifft(h,axis=1)*D
    p=np.zeros_like(h);p[:,idx]=np.fft.fft(arcsine(ht),axis=1)[:,idx]/D;pn=np.fft.ifft(p,axis=1)*D;H=sine(pn)
    response=lambda hh:op@hh.ravel()/D
    err=response(H)-rhs;cost=np.linalg.norm(err)
    for _ in range(iters):
        # gradient w.r.t. complex raw shaped Fourier coefficients, normalized
        # so identity/ideal stripe diagonal observations have unit curvature.
        v=(op.conj().T@err).reshape(L,D);mag=abs(pn);der=np.full_like(mag,-1/3)
        np.divide(mag*np.cos(mag)-np.sin(mag),mag**3,out=der,where=mag>1e-6)
        grad=np.fft.fft(np.sinc(mag/pi)*v+der*pn*np.real(np.conj(pn)*v),axis=1)[:,idx]/D
        for step in (1.5,.75,.3,.1,.03):
            p2=p.copy();p2[:,idx]-=step*grad;pn2=np.fft.ifft(p2,axis=1)*D;h2=sine(pn2);rr=response(h2)-rhs;cc=np.linalg.norm(rr)
            if cc <cost*(1-1.e-12):p,pn,H,err,cost=p2,pn2,h2,rr,cc;break
        else:break
        if cost<1e-7:break
    return [(float(np.linalg.norm(p[i])),pn[i],H[i]) for i in range(L)],smin,smax,float(cost/np.linalg.norm(rhs))


def prep(w,b,L,k,guard,cal,iterations):
    n=w.shape[1];m=w.shape[0];K=ceil(n/L);cap=b*K+ceil(guard/L);eta=10**(-(1.3+.4*log2(L))/10);pretrans=10**(-(.5+.2*log2(L))/10);G=k*k*m/eta
    masks=[dict(H=np.zeros((m,K),complex),parts=[],alpha=np.zeros(m),beta=np.zeros(K),intrans=pretrans,greq=G/L,
                  info=dict(b=b,cap=cap,loss_db=-10*np.log10(eta))) for _ in range(L)];sing=[];errs=[]
    for g in range(0,m,b):
        arr=w[g:g+b];parts,sv,mx,err=compile(arr,b,L,k,guard,cal,iterations);sing+=[(sv,mx)];errs.append(err)
        for i,(norm,pn,H) in enumerate(parts):masks[i]['parts'].append((len(arr)/m,norm,pn,H))
    return dict(masks=masks,alpha=np.full(L,1/L),g=G,b=b,L=L,K=K,cap=cap,n=n,m=m,
                min_observation_singular=min(s for s,mx in sing),max_observation_singular=max(mx for s,mx in sing),max_compiler_row_group_error=max(errs))


def case(n,b,L,kind,level,cal,k,epi,drift=False):
    w,v,x=data(n,n,L,kind);a=prep(w,b,L,k,16,cal,28);d=prep(v,b,L,k,16,cal,28);pre=max(1.,a['g']/100,d['g']/100)
    p1=pars(level);p2=p1.copy()
    if drift:p2['delay_ps']+=.012;p2['phase_sd']+=.006
    I=np.eye(n,dtype=complex);h,_,_=apply(a,I,pre,epi,17,model(a,I,p1,True));q,_,_=apply(d,I,pre,epi,17,model(d,I,p2,True))
    y,_,rr=apply(a,x,pre,epi,17,model(a,x,p1));z,_,ss=apply(d,y,pre,epi,17,model(d,y,p2));truth=x@w.T@v.T
    h=h.T;q=q.T;nsp=1.58;Q=lambda H,G:nsp*((pre-1)/pre)*(H@H.conj().T)+nsp*(G/pre-1)*np.eye(n)
    tot=q@Q(h,a['g'])@q.conj().T+Q(q,d['g']);noise=np.trace(tot).real/BRIGHTNESS
    er=np.sum(abs(z-truth)**2,axis=1);power=np.sum(abs(truth)**2,axis=1)
    return dict(n=n,b=b,L=L,case=kind,actual=level,calibrated=cal,k=k,epi=epi,drift=drift,operator_pair=relative(q@h,v@w),
       ordinary=relative(z[:-1],truth[:-1]),targeted=relative(z[-1],truth[-1]),max_total_with_ASE=float(np.max(np.sqrt((er+noise)/power))),
       min_linear_program_observation_singular=a['min_observation_singular'],max_linear_program_observation_singular=a['max_observation_singular'],
       max_compiled_block_error=max(a['max_compiler_row_group_error'],d['max_compiler_row_group_error']),
       pair_burst_pump_amp_fj_mac=(rr['burst_pump_amp_elec_pj']+ss['burst_pump_amp_elec_pj'])*1000/(2*n*n),
       max_mean_slot_mw=max(rr['max_mean_control_mw'],ss['max_mean_control_mw']),max_amp_db=float(10*np.log10(max(pre,a['g']/pre,d['g']/pre))))


def main():
    rows=[]
    for n,b,L in ((16,2,2),(32,3,4),(64,2,8)):
        for kind in ('dense','ones'):
            for level in ('crossover','envelope','delay','joint'):
                for cal,k,drift in [('ideal',1.65,False),(level,1.65,False),(level,2.15,False), (level,1.65,True)]:
                    rows.append(case(n,b,L,kind,level,cal,k,1.,drift))
    record(34,parent=[31,32],name='Calibrated joint cross-stripe Bragg prewarping over the measured temporal transfer of every native basis tooth',
      construction='With a measured time sorter F[j,r,t], form the exact complex transfer from L finite shaped pump spectra to B native output rows. Initialize via joint Moore–Penrose inverse of the small-conversion design A[(o,j),(r,k)]=FFT(F[j,r])[oK+K−1−k]. Program finite drive p[r,k]; the exchange-only undepleted local conversion is H=sine(p[r,t]). Refine all L spectra against the selected B×N transfer simultaneously using the exact adjoint of FFT(H F), leaving guards at their physical locations. This allows coherent out-of-stripe fractional-frequency leakage to take part in the computation. W alone selects the program. Compare calibration against ideal hardware to calibration on measured 2ps switch crossover/outer window, .1ps arm skew and all combined. Evaluate actual two-stage loaded cascades, with fresh held-out X and independently compiled W2; native compactor remains ideal.',
      hypothesis='Some large 031 finite-gate errors are deterministic and invertible. A controller aware of analog branch mixing can program it directly, instead of filtering every parasitic frequency or accepting a fixed error. Worst-conditioned envelope/basis combinations impose a gain and loading cost even when small-signal calibration fits.',
      falsifier='Use independent unitary/dense matrices and a bounded constant-preserving case. Apply the physical time traces to arbitrary X, compare complete native basis transfer and four-field loaded metrics, repeat 12fs arm skew+0.006rad drift in the second guide without compiler refresh, and compute both physical gain placements and 5dB-NF amplifier covariance. Calibration and X are independent. A success remains a finite test on the designated family with no temporal output filter errors.',
      constraints='Full phase-stable calibration of each native basis tooth over all L short optical branches is needed for electronic offline W compilation. Physical compilation and fresh weight acquisition costs are outside the energy model, as are output time router, compactor and alternate nonlinear pathways. The solver explicitly pays finite pump bandwidth, delivered energy and single-visit matched-mode survival. Pulse durations scale T/L and causality/finite transition includes a separate ideal echo aperture. Output linear map is collected on intended teeth with frozen phase; true realized envelope regeneration remains open.',tested=rows)
if __name__=='__main__':main()
