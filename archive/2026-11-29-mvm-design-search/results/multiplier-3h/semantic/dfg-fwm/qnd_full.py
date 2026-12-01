"""Full-band real-accumulator QND MVM with phase-coded resident input.
Each visit rotates real auxiliary b and the matching quadrature of its two
fresh shaped weights by an exactly known function of local input intensity.
"""
from math import ceil,pi,sqrt,gcd
import numpy as np
from bs_modes import relative,record
from qnd_pair import UB,EU,RATIO,ETA_A,ETA_B,RET
from residue_time import data


def compile(w):
    m,n=w.shape;R=1;D=2**int(ceil(np.log2(8*(m+n+4))));j=np.arange(n);i=np.arange(m);freq=R+i[:,None]-j[None,:]
    # For a fixed physical pump frequency d, only row i=d+j-R may enter
    # native column j. A DFT across j modulates the resident input by delays.
    raw=np.zeros((n,D),complex);raw[j[None,:],freq%D]=w
    spec=np.fft.fft(raw,axis=0)/n;P=np.fft.ifft(spec,axis=1)*D
    assert np.isclose(np.mean(abs(P)**2,axis=1).sum(),np.linalg.norm(w)**2/n)
    return dict(w=w,D=D,R=R,weights=P,n=n,m=m,phase=np.exp(2j*pi*np.outer(j,j)/n),take=R+np.arange(m),
        source_count=2*(m+n-1),raw_b_signed_span=2*max(n-1-R,m+n+R-2)*.025)


def order(n,style,c):
    if style=='sequential':return np.arange(n)
    if style=='palindrome':return np.arange(n) if c%2==0 else np.arange(n-1,-1,-1)
    if style=='dispersed':
        choices=[v for v in range(1,n) if gcd(v,n)==1];stride=min(choices,key=lambda s:abs(s/n-.618));return ((np.arange(n)*stride+c)%n)
    if style=='symmetric_dispersed':
        a=order(n,'dispersed',c//2);return a if c%2==0 else a[::-1]
    raise ValueError(style)


def stage(z,x,g,G,K,life,style,correct,loss,mode='depleted'):
    n,m,D=z['n'],z['m'],z['D'];a=x*sqrt(UB*ETA_A);A=np.fft.ifft(a[:,None,:]*z['phase'][None,:,:],n=D,axis=2)*D
    mag=abs(A);total_dose=g*g*np.sum(mag**2,axis=1);dose=g*g*n*np.sum(abs(a)**2,axis=1)
    assert np.max(abs(total_dose-dose[:,None]))<2e-8*(1+max(dose))
    aphase=np.divide(np.conj(A),mag,out=np.zeros_like(A),where=mag>1e-13);u=sqrt(2)*g*mag/sqrt(K);sn=np.sin(u);co=np.cos(u)
    p=z['weights']/(g*sqrt(G*ETA_A*ETA_B*K));pp=np.mean(abs(p)**2,axis=1);E=np.maximum(pp,1e-20);init=np.zeros((len(x),D));bf=init.copy();linear=init.copy()
    # After source, finite phase-space angle depends on local a and is
    # independent of the orientation/magnitude of the written weight S.
    wproj=np.real(p[None,:,:]*np.conj(aphase));damp=np.exp(-dose);phi=np.divide(-np.expm1(-dose),dose,out=np.ones_like(dose),where=dose>1e-12)
    corr=(1/phi if correct else np.ones_like(phi));inv=0.;bamp=0.;regular=0.;fresh=0.;modes=np.zeros(n);vis=np.zeros(n);neg_min=1.;trans=10**(-loss/10);ret=.99*10**(-(.8+.3/sqrt(K))/10)
    t=0;peaks=0.;mode_extraction=0.;mean_col_energy=[]
    for c in range(K):
        for k in order(n,style,c):
            b0=bf;C=wproj[:,k];s=sn[:,k];h=co[:,k];y=sqrt(2)*C*s
            if mode=='depleted':bf=b0*h+y
            else:bf=b0+2*g/sqrt(K)*np.real(p[k]*A[:,k]);h=np.ones_like(h)
            linear+=2*g/sqrt(K)*np.real(p[k]*A[:,k]);pout=p[k]+aphase[:,k]*(C*(h-1)-b0*s/sqrt(2))
            pr=np.mean(abs(pout)**2,axis=1);bE=np.mean(bf*bf,axis=1);bE0=np.mean(b0*b0,axis=1)
            if mode=='depleted':inv=max(inv,float(np.max(abs(2*(pp[k]-pr)-(bE-bE0)))/(1+2*pp[k]+max(bE0))))
            overlap=np.mean(pout*np.conj(p[k]),axis=1)/E[k];modes[k]+=np.mean(np.minimum(1,abs(overlap)**2));neg_min=min(neg_min,float(min(overlap.real)));vis[k]+=1
            fresh+=2*pp[k];peaks=max(peaks,float(max(bE)));mode_extraction+=np.mean(np.maximum(0.,bE-bE0));t+=1
            if t<K*n:bamp+=np.mean(bE)*(1-trans)/.121
    read=sqrt(G*ETA_B/UB);Y=np.fft.fft(bf,axis=1)[:,z['take']]/D*read*corr[:,None];Ylin=np.fft.fft(linear,axis=1)[:,z['take']]/D*read
    assert relative(Ylin,x@z['w'].T)<1e-8
    match=modes/vis;scheduled=2*np.sum(pp*(1+(K*life-1)*(1-ret*match)))/life
    xamp=(K*n-1)*EU*(1-trans)*np.mean(np.sum(abs(x)**2,axis=1))/.121
    boost=G*corr**2;outamp=EU*np.mean((1-1/boost)*np.sum(abs(Y)**2,axis=1))/.121
    return Y,dict(one_symbol_fresh_charge_dual_optical_pj=fresh,same_program_scheduled_optical_pj=float(scheduled),
           input_loop_amp_elec_pj=float(xamp),all_raw_accumulator_loop_amp_elec_pj=float(bamp),final_boost_elec_pj=float(outamp),
           fresh_all_pj=float(fresh/.25+xamp+bamp+outamp),scheduled_all_pj=float(scheduled/.25+xamp+bamp+outamp),
           smallest_mean_control_overlap_real=neg_min,min_mean_return_mode_ratio=float(min(match)),worst_invariant=inv,peak_accumulator_mean_mw=peaks/.04,
           mean_pump_draw_into_accumulator_positive_pj=mode_extraction,max_control_power_mw=2*max(pp)/.04,
           highest_terminal_gain_db=float(10*np.log10(max(boost))),max_native_energy_dose=float(max(dose)),min_norm_scalar_factor=float(min(phi)),
           mean_zero_depletion_ratio=relative(Y,Ylin))


def run(n,m,K,g,G,life,style,correct,case,lossmodel,seed=82):
    w,v,x=data(n,m,1,case,seed);a=compile(w);d=compile(v);loss={'zero':0.,'low':.02+.03/sqrt(K),'route':.2+.3/sqrt(K)}[lossmodel]
    y,r=stage(a,x,g,G,K,life,style,correct,loss);z,s=stage(d,y,g,G,K,life,style,correct,loss);truth=x@w.T@v.T
    f=1000/(2*n*m);return dict(n=n,m=m,K=K,g40_per_sqrtpj=g,G=G,life=life,style=style,correct=correct,case=case,loss_model=lossmodel,
       per_visit_data_and_accumulator_loss_db=loss,native_basis_undepleted_proven=True,complex_ordinary=relative(z[:-1],truth[:-1]),bounded_stress=relative(z[-1],truth[-1]),
       max_native_ideal=float(max(np.max(abs(t)) for t in (x,x@w.T,truth))),fresh_every_visit_partial_fj_mac=(r['fresh_all_pj']+s['fresh_all_pj'])*f,
       scheduled_pump_and_boost_partial_fj_mac=(r['scheduled_all_pj']+s['scheduled_all_pj'])*f,source_pump_two_distinct_bands=a['source_count'],
       individually_fixed_native_converter_and_mirror_pump_extra=2,whole_aux_raw_first_order_span_thz=a['raw_b_signed_span'],
       first_mask_visits=n*K,first_active_guide_count_folded=1,first_all_parallel_sections=n*K,macs_per_first_visit=m/K,
       all_m_positive_idler_coordinates_in_a_common_accumulator=True,unprogrammed_negative_idlers_are_conjugate_replicas=True,first=r,second=s)


def main():
    rows=[]
    for n,m in ((8,8),(23,31),(32,32),(64,64)):
        for case in (('dense','ones') if n==m else ('dense',)):
            for K in (1,2,4,8,16):
                for g,G,life,style,corr,loss in ((.179,16.,1,'sequential',False,'route'),(.179,16.,17,'sequential',True,'route'),
                    (.5,16.,17,'sequential',True,'route'),(.5,16.,17,'symmetric_dispersed',True,'route'),
                    (.5,16.,17,'symmetric_dispersed',True,'low'),(1.,4.,17,'symmetric_dispersed',True,'zero')):
                    rows.append(run(n,m,K,g,G,life,style,corr,case,loss))
    record(38,parent=37,name='Phase-cycled full-band QND Hankel/Toeplitz Fourier sum with one real optical accumulator and a scalar norm correction',
      construction='Keep data a and the real retarded-time readout b in a common serial optical module. Send successive native data phase ramps D_k(j)=exp(2πikj/n). At SFG control offset d, let S_k[d]=(1/n) Σ_j W[d+j−R,j] exp(−2πikj/n) with R=1, omitting invalid row addresses. Supply its fixed conjugating mirror D_k(t)=S_k(t)* to the DFG program port. This is a full rectangular Toeplitz map per visit or an equivalent input-reversed Hankel map. Sum_k S_k(t) a_k(t) contains exactly the m positive consecutive frequencies R..R+m−1 of Wx; negative output copies carry the conjugates. Unwanted first-order negative contributions cancel across k by DFT orthogonality even when mask supports overlap. Select that m-tooth band and apply a fixed frequency translation back to native. No row-specific reindexer or spectrally resolved receiver bank. Both optical programs consume 2(m+n−1) physically distinct frequencies; the largest first-order auxiliary width including both sign halves fits 6.35THz at width 64. Only nm useful native MACs per completed MVM.',
      hypothesis='Under perfectly balanced simultaneous SFG/DFG and real b, the actual four-field response at every retarded time is a rotation: b_new=b_old cos u +sqrt(2) C sin u, C=Re(S a)/|a|, u=sqrt(2)g|a|. Importantly the DFT phase ramps obey sum_k |a_k(t)|²=n||a||² at every time, even for worst-crest bounded inputs. Split each mask over K complete phase cycles, with individual coupling g/sqrt(K) and pump amplitude S/sqrt(K). Total cold shaping energy stays fixed. In the large-K product limit, the last b approaches (1−exp(−A))/A times its target with A=g²n||a||². One per-vector optical-power estimate and known scalar high-band gain can remove that droop; no sampling of the instantaneous temporal envelope is required. The original linear Fourier decomposition is exact for arbitrary real or complex W/X because the positive and negative final output supports do not overlap.',
      falsifier='Integrate the exact finite-pump rotation and both outgoing programs at every sample for each visit. Verify full undepleted Fourier response and all pump-energy balance invariants, then cascade two unrelated dense matrices on independently bounded complex X and real constant-preserving targets. Compare sequential, reversed/coprime phase order and finite K, with or without scalar correction. Price ordinary loss-restoring gain on both circulating data and all frequencies of the accumulator, terminal gain, and feedback-mode or every-visit fresh optical masks. The scalar correction can require prohibited gain or inadequate precision. Count source-tooth union and actual K n visits with no MAC inflation.',
      constraints='Two simultaneous equal-strength phase-matched nonlinear processes with photon-energy-compatible mirrored weight programs over two separate wavelength bands. Both matching and phase correlation require measurement. Fixed conjugating program copier, output native converter, DFT delay code, real-accumulator preservation, packet synchronism and 1% scalar norm tap/control unpriced. Source-tooth count excludes two designated fixed controls, shown separately. Cold pulse energies and actual matched-return overlap are calculated; a long K×n-lap optical memory and coherent reinjection can erase savings. Regenerative input/output loop boosts use 12.1% wall to added light and include intermediate whole-accumulator energy. They do not include bias power or vacuum/ASE backaction; minimum noise and full mismatch analyses remain important. Counts in the N=64 scalar-corrected high-dose cases can be attractive only when physical gain and full-scale errors pass. Finite-duration high-order harmonic support exceeds first-order bandwidth when strongly driven.',tested=rows)
if __name__=='__main__':main()
