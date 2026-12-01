"""Fully optical linear compilation from a signed raw W column-comb stream.
One real Walsh covers all weight addresses and its conjugated mirror, enabling
a single reciprocal nonlinear preparer even for unrestricted main pump spectra.
"""
from math import pi,ceil,sqrt,log2
import numpy as np
from scipy.linalg import hadamard
from qnd_pair import UB,ETA_A,ETA_B,RATIO,EU
from qnd_cosine import theta
from qnd_boundaries import integrate
from bs_modes import record,relative
from residue_time import data


def transform(n,angle,phase,seed):
    rng=np.random.default_rng(seed);U=np.eye(n,dtype=complex);h=1
    while h<n:
        for off in range(0,n,2*h):
            for k in range(h):
                t=pi/4+angle*rng.normal();u,v=U[off+k].copy(),U[off+k+h].copy()*np.exp(1j*phase*rng.normal())
                U[off+k]=(np.cos(t)*u+np.sin(t)*v);U[off+k+h]=(np.sin(t)*u-np.cos(t)*v)
        h*=2
    assert np.linalg.norm(U.conj().T@U-np.eye(n))<1e-10
    return U


def layer(w,x,K,g,G,gp,gr,level,angles,deskew,ext,life):
    m,n=w.shape;assert n>1 and n&(n-1)==0;L=n;D=2**ceil(log2(8*(m+n+2)));j=np.arange(n);f=np.fft.fftfreq(D)*D;C=hadamard(n);U=transform(n,*angles,seed=n*51+81)
    P=m+n-1;H=n-1;ctx=np.zeros((n,P));r=1+np.arange(m);loc=H+r[:,None]-j[None,:];ctx[j[None,:],loc-1]=w
    # Positive raw slots 1..P and their negative copies natively encode the
    # real values once. Detuning from native carrier is explicit, no variable
    # per-mask RF Fourier coefficients are synthesized electrically.
    rng=np.random.default_rng(523);dt=rng.normal(size=n)*deskew;freq=np.arange(1,P+1);phase=np.exp(-2j*pi*dt[:,None]*.025*freq[None,:]);rawp=U@(ctx*phase)/sqrt(n);rawm=U@(ctx*phase.conj())/sqrt(n)
    target=C@ctx/n;scaled=1/(g*sqrt(G*ETA_A*ETA_B*K));pplus=rawp*scaled;pminus=rawm*scaled
    p_nom=np.mean(np.sum(abs(target*scaled)**2,axis=1));ret=.99*10**(-1.1/10);cnt=K*n;fref=(min(8,cnt)+(cnt-min(8,cnt))*(1-ret))/cnt
    # The reciprocal copier transfers one quadrature of the raw command; any
    # non-real transform phase changes its real-time projection. Both physical
    # spectrum halves see the same passive interferometer but not conjugate U.
    re=(pplus+pminus.conj())/2;slot_energy=np.mean(np.sum(abs(re)**2,axis=1));coverage=2*slot_energy
    ang=theta(coverage,gp,fref,1,ret,1);st=np.sin(ang);ct=np.cos(ang);qref=ang*ang/(2*RATIO*gp**2);bal=taper=10**(-ext/20)
    shape=np.zeros((n,D),complex);diffres=[];max_wrong=0.
    for k in range(n):
        # Low selects the positive sideband, high the conjugated negative side;
        # actual finite rejection makes the other side a real spurious program.
        ids=np.arange(1,P+1);shape[k,(ids-H)%D]=re[k];shape[k,(-ids-H)%D]+=bal*re[k].conj()
    prog=np.fft.ifft(shape,axis=1)*D;rawE=2*(np.sum(abs(pplus)**2)+np.sum(abs(pminus)**2))/st**2
    srcEta=10**(-(level*log2(n)+.5)/10);rawbuy=rawE*K/srcEta;warm=qref*(min(8,cnt)+(cnt-min(8,cnt))*(1-ret));B=np.zeros((len(x),D));ideal=B.copy();energy=0.;loss=1-10**(-(.2+.3/sqrt(K))/10);a=x*sqrt(UB*ETA_A)
    A=np.fft.ifft(a[:,None,:]*C[None,:,:],n=D,axis=2)*D;mag=abs(A);uu=sqrt(2)*g*mag/sqrt(K);cs=np.cos(uu);sn=np.sin(uu);pp=np.divide(A.conj(),mag,out=np.zeros_like(A),where=mag>1e-13)
    for c in range(K):
        seq=np.arange(n) if c%2==0 else np.arange(n)[::-1]
        for l,k in enumerate(seq):
            B=B*cs[:,k]+sqrt(2)*np.real(prog[k]*np.conj(pp[:,k]))*sn[:,k];ideal+=2*g/sqrt(K)*np.real(prog[k]*A[:,k]);
            if c*n+l<cnt-1:energy+=loss*(EU*np.mean(np.sum(abs(x)**2,axis=1))+np.mean(B**2))/.121
    dose=g*g*n*np.sum(abs(a)**2,axis=1);corr=dose/(-np.expm1(-dose));rd=np.fft.fft(B,axis=1)/D;mask=np.isin(f,np.arange(1,m+1));rd*=np.where(mask,1.,taper)
    src=np.fft.ifft(rd,axis=1)*D;rq=pi/(2*gr);_,yo,_=integrate(src,np.full(D,rq),gr,'read');Y=np.fft.fft(yo,axis=1)[:,1:m+1]/D*sqrt(G*ETA_B/UB)*corr[:,None];read=(RATIO-1)/RATIO*rq*rq*(1-ret)
    amp=EU*np.mean((1-1/(G*corr*corr))*np.sum(abs(Y)**2,axis=1))/.121
    lin=np.fft.fft(ideal,axis=1)[:,1:m+1]/D*sqrt(G*ETA_B/UB)
    return Y,dict(raw_weight_source_delivered_pj=rawbuy,prep_mono_warm_pj=warm,read_mono_warm_pj=read,all_gain_elec_pj=energy+amp,
        partial_elec_pj=(rawbuy+warm+read)/.25+energy+amp,arithmetic_undepleted_basis_trace=relative(lin,x@w.T),mask_compiler_rmse=relative(re,target*scaled),
        real_raw_command_physical_frequency_addresses=2*P,positive_program_degrees_per_column=m,core_dual_weight_band_teeth=2*P,extra_two_fixed_control_carriers=2,
        processor_bandwidth_thz=2*P*.025,core_raw_first_mix_thz=2*P*.025,stored_raw_columns=n,installed_parallel_two_by_two=int(n*log2(n)/2),
        max_raw_group_alignment_ps=40*(n-1),waveguide_traversals_with_prep=2*cnt+1,required_locked_dual_process_reference_angle=ang,
        max_reference_mw=qref/.04,source_loss_db=level*log2(n)+.5)


def test(n,K,case,pg,rg,level,angle,phase,deskew,ext):
    w,v,x=data(n,n,1,case);x=x.real;settings=(K,.179,16.,pg,rg,level,(angle,phase),deskew,ext,1)
    y,a=layer(w,x,*settings);z,d=layer(v,y,*settings);truth=x@w.T@v.T
    return dict(n=n,K=K,case=case,g_preparer=pg,g_read=rg,passive_walsh_layer_db=level,coupler_angle_sd=angle,arm_phase_sd=phase,arm_delay_sd_ps=deskew,
         sideband_filter_db=ext,fresh_W_partial_fj_mac=(a['partial_elec_pj']+d['partial_elec_pj'])*1000/(2*n*n),ordinary=relative(z[:-1],truth[:-1]),
         bounded=relative(z[-1],truth[-1]),first=a,second=d)


def main():
    rows=[]
    for n,K in ((16,2),(32,2),(64,4)):
        for case in ('dense','ones'):
            for pg,rg,lev,an,ph,sk,ext in ((.179,.179,.4,0.,0.,0.,50),(1.,1.,.4,0.,0.,0.,50),(2.,1.,.4,0.,0.,0.,50),
                  (1.,1.,.4,.015,.03,.005,30),(1.,1.,.4,.015,.03,.05,30),(1.,1.,.4,0.,0.,0.,20),(1.,1.,2.,.015,.03,.005,30)):
                rows.append(test(n,K,case,pg,rg,lev,an,ph,sk,ext))
    record(47,parent=[38,42,44],name='Raw signed matrix-column combs compiled optically through a shared Walsh interferometer and reciprocal QND twin writer',
      construction='Input the raw matrix as n optical packets. In packet j, W_ij occupies signed amplitude at the fixed two sidebands ±(n−1+1+i−j) around the command carrier. All physical source frequencies across packets are counted; two sidebands encode the same real value. Route and align n time packets through one real n×n Walsh network acting across every spectral address simultaneously. With ideal transfer it emits the required native ± control-code sum S_k[d]=Σ_j H_kj W_(d+j−1),j / n, including its conjugated mirror from the other input sideband. Supply this real retarded-time command to a reciprocal QND preparer with a stationary mono reference. Filter the positive sideband in the difference-band control and the negative one in the sum-band control to obtain exact twins up to known common carrier offsets (the unused halves are charged). Main data receives the matching native ± phase codes, the accumulated positive readout is filtered and downconverted with a loaded fixed reference. This system requires no electronic measurement or nonlinear W-dependent numerical encoding of the actual optical operand.',
      hypothesis='The twin-preparation shortcut of 044 can support the original narrow 038 main mask and arbitrary signed raw columns when two mirror spectral bands encode each raw W, and a REAL Walsh, rather than a complex Fourier, transforms their time indices. It trades an n×n fixed spatial transform, 1-to-n packet alignment and duplicated optical bandwidth for removal of the weighted-comb digital acquisition step and the costly nonlinear OPA copier.',
      falsifier='Evaluate complete composed W1/W2 fields with passive butterfly coupling, path phase, 5–50fs delay errors, phase-coded loaded nonlinear core and actual read translator. Track wrong-side spectral leakage at 20–50dB and the full source pJ charged for passive Walsh insertion. A Hermitian raw command requires both sidebands and its physical power is charged twice; 254 raw frequencies at N64, 6.35THz raw width and 192 static spatial 2×2 devices are required. Ordinary fixed row-address raw input would need a column-dependent optical shifter; the stated input encoding supplies physically indexed diagonal-sideband frequencies.',
      constraints='One signed W value occurs once in the application payload and consumes a physically symmetric sideband pair. Correct timing is a fixed inverse plus gain by raw source brightness; no unknown W feedback. The passive spatial processor requires multiport routing and output serialization in addition to counted 2×2 devices, and assumes 0.4dB per transform layer plus 0.5dB at baseline. Cui et al. report about 20dB over four stages on a different system; actual phase-stable losses require measurement. Weights and twin control reacquired every visit here, read reference warm, no support RF/lock bias or quantum-noise budget. Out-of-native rejection at the last boundary is ideal after the shown physical filter and read translator; full residual handoff separately tested in 042.',sources=['https://www.nature.com/articles/s41467-025-59107-4'],tested=rows)
if __name__=='__main__':main()
