"""Native-frequency vacuum propagation and optical readout backaction for QND sums.
Independent complex vacuum bins have quadrature variance 1/4. A unitary FFT
between spectral and temporal modes explicitly retains this normalization.
"""
from math import sqrt,ceil,pi
import numpy as np
from bs_modes import record,relative,BRIGHTNESS
from qnd_pair import UB,ETA_A,ETA_B
from qnd_full import order
from residue_time import data


def weights(w,standing):
    m,n=w.shape;D=2**int(ceil(np.log2(2*(m+n+4))));j=np.arange(n);i=np.arange(m);freq=1+i[:,None]-j[None,:];raw=np.zeros((n,D),complex)
    # iq code for all complex operands, or cosine-only code for real signed W.
    raw[j[None,:],freq%D]=w*(.5 if standing else 1.)
    if standing:raw[j[None,:],(-1-i[:,None]-j[None,:])%D]+=w/2
    co=np.fft.fft(raw,axis=0)/n;P=np.fft.ifft(co,axis=1)*D
    return P,D,np.exp(2j*pi*np.outer(np.arange(n),np.fft.fftfreq(D)*D)/n)


def vac(rng,shape):return (rng.normal(size=shape)+1j*rng.normal(size=shape))/2


def trace(w,xi,K,G,style,standing,band,loss,rng,env=True,p_only=False):
    m,n=w.shape;N=len(xi);P,D,phase=weights(w,standing);root=sqrt(D);raw=np.fft.fftfreq(D)*D;allowed=np.abs(raw)<=m+n-1
    # g S coefficients combine; the zero-brightness QND transfer is independent
    # of g when an opposite source-power adjustment holds nominal gain fixed.
    p=P/(sqrt(G*ETA_A*ETA_B)*K);a=np.zeros((N,D),complex);a[:,:n]=sqrt(ETA_A)*xi
    if env:a+=np.c_[sqrt(1-ETA_A)*vac(rng,(N,n)),vac(rng,(N,D-n))]
    b=vac(rng,(N,D)) if env else np.zeros((N,D),complex)
    if p_only:b=1j*rng.normal(size=(N,D))/2
    if band=='confined':a[:,n:]=0
    ell=10**(-loss/10);nsp=1.58;ex=sqrt((1/ell-1)*2*nsp);sid=0
    for c in range(K):
        for j in order(n,style,c):
            at=np.fft.ifft(a*phase[j],axis=1)*root
            delta=-2j*np.conj(p[j])*b.imag;da=np.fft.fft(delta,axis=1)/root*np.conj(phase[j])
            if band=='confined':
                da[:,n:]=0
                # Second-order exact Hamiltonian term from commutators of
                # separately targeted temporal channels on one finite register.
                mid=np.fft.ifft(da*phase[j],axis=1)*root
                b+=2*np.real(p[j]*(at+.5*mid))
            else:b+=2*np.real(p[j]*at)
            a+=da;sid+=1
            if band=='filtered':
                a[:,n:]=vac(rng,(N,D-n)) if env else 0
                bb=np.fft.fft(b,axis=1)/root;bb[:,~allowed]=vac(rng,(N,np.sum(~allowed))) if env else 0;b=np.fft.ifft(bb,axis=1)*root
            if env and loss and sid<K*n:
                extra=ex*vac(rng,(N,D));a[:,:n]+=extra[:,:n];b+=ex*vac(rng,(N,D))
    # All finite positive native m slots are restored; negative mirror, rest and
    # retained operand are traced out. This is an explicit optical noise path.
    o=np.fft.fft(b,axis=1)[:,1:m+1]/root*sqrt(G*ETA_B)
    if env:o+=sqrt(G*(1-ETA_B))*vac(rng,(N,m))+sqrt((G-1)*(2*nsp-1))*vac(rng,(N,m))
    return o,a[:,:n]


def test(n,m,K,G,style,standing,band,loss,samples):
    w,v,x=data(n,m,1,'dense');rng=np.random.default_rng(994+n);src=vac(rng,(samples,n));z,aa=trace(w,src,K,G,style,standing,band,loss,rng)
    yy,_=trace(v,z,K,G,style,standing,band,loss,rng);truth_noise=np.sqrt(np.mean(yy.real**2)/BRIGHTNESS)
    zeros=np.zeros_like(src);pr,_=trace(w,zeros,K,G,style,standing,band,0,rng,env=False,p_only=True)
    probe=np.eye(n);out,ax=trace(w,probe,K,G,style,standing,band,0,rng,env=False);ang,_=trace(w,1j*probe,K,G,style,standing,band,0,rng,env=False)
    assert relative(out,w.T)<1e-8
    if standing:assert np.max(abs(ang))<1e-8
    else:assert relative(ang,1j*w.T)<1e-8
    # Initial idler p-only vacuum itself has positive-frequency coefficients.
    # Subtract its exactly propagated unperturbed part using identical RNG seeds
    # so the statistic below isolates just new q_B caused by data backaction.
    rr=np.random.default_rng(1873);bb,_=trace(w,zeros,K,G,style,standing,band,0,rr,env=False,p_only=True)
    rr=np.random.default_rng(1873);D=weights(w,standing)[1];bin=1j*rr.normal(size=(samples,D))/2
    if band=='filtered':
        ff=np.fft.fft(bin,axis=1);ff[:,abs(np.fft.fftfreq(D)*D)>n+m-1]=0;bin=np.fft.ifft(ff,axis=1)
    b0=np.fft.fft(bin,axis=1)[:,1:m+1]/sqrt(D)*sqrt(G*ETA_B)
    return dict(n=n,m=m,K=K,G=G,style=style,standing=standing,band=band,loop_loss_db=loss,samples=samples,
      two_stage_real_vacuum_rms_native=float(truth_noise),two_stage_imag_vacuum_rms_native=float(np.sqrt(np.mean(yy.imag**2)/BRIGHTNESS)),
      shot_to_unit_native_snr_db=float(-20*np.log10(truth_noise)),
      max_output_coordinate_real_vacuum_sd=float(max(np.std(yy.real,axis=0))/sqrt(BRIGHTNESS)),
      idler_p_only_added_output_qB_backaction_rms_photonunits=float(np.sqrt(np.mean(abs(bb-b0)**2))),normalized_same_by_sqrt_brightness=float(np.sqrt(np.mean(abs(bb-b0)**2)/BRIGHTNESS)),
      ideal_basis_error=relative(out,w.T),input_recovery_basis=relative(ax,sqrt(ETA_A)*probe),complex_imag_input_real_port_rejection_or_i_retention=float(np.linalg.norm(ang)/np.linalg.norm(w)),
      source_union_two_bands=2*(2*m+n if standing else m+n-1),data_quantum_modes=n if band=='confined' else D)


def main():
    rows=[]
    for n,m in ((8,8),(16,23),(32,32),(64,64)):
        for K,style,loss in ((1,'sequential',0.),(2,'palindrome',0.),(2,'sequential',0.),(2,'palindrome',.05),(2,'palindrome',.4),(4,'symmetric_dispersed',.35)):
            for st in (False,True):
                for band in ('confined','filtered','flat'):
                    rows.append(test(n,m,K,16,style,st,band,loss,96 if n>=32 else 256))
    record(39,parent=38,name='Symmetric standing-wave QND Hankel programs that suppress ordered readout backaction on signed real coordinates',
      construction='Replace the one-sided programmed response by a cosine series: the Fourier-code control address for column j carries W_ij/2 at both +(i+1)−j and −(i+1)−j. Over one full code cycle Re[Σ S_k a_k] depends only on Re(x), for every target W. Real signed row outputs occupy the desired positive frequencies with conjugate negatives and no input imaginary quadrature response. This uses more spectral control addresses. For an ideal confined data register each undepleted QND coupling has real Gaussian generator qB′=M_k rA, rA′=J M_kᵀ pB, pB′=0. Its exact second term is M_k J M_kᵀ pB/2. A palindromic sequence cancels all antisymmetric ordering corrections, leaving M_total J M_totalᵀ/2. Standing-wave coding makes M_total act only on commuting input q coordinates, so this term vanishes exactly. An ordinary flat guide also couples previously missing vacuum bins; compare a full finite grid, external spectral filtering and actual in-guide isolation explicitly.',
      hypothesis='Classically unchanged input amplitude can still receive quantum backaction that enters subsequent coherent output additions. A time-symmetric sequence and a W-coupled standing-wave code remove that specific backaction in the ideal real-coordinate generator. Coherent data, vacuum outputs and independent amplifier reservoirs must still contribute shot noise.',
      falsifier='Inject independent Wigner-normalized quadrature vacua on every modeled optical port and both terminal/loop gain paths at 5dB noise figure. Propagate two separately programmed MVMs with a unitary FFT over both real/imaginary coordinates. Verify real and imaginary basis transfer separately, retained input on a deterministic vacuum-readout test, and subtract initial pB vacuum exactly from a matched noiseless test to isolate order-induced backaction. Compare palindrome/sequential, in-guide data confinement vs true populated flat-band outside vacuum with or without spectral reset, and 0–0.4dB per-visit regenerative loss. Independent Monte Carlo seeds are fixed and sample sizes given.',
      constraints='This is the zero-bright-data Gaussian limit with classical weight pumps. Nonlinear fluctuations of both independently coherent pump fields around bright data, the nonclassical noise injected by a physical conjugating weight copier, beam-skew imbalance and actual gain saturation require separate tests. Terminal gain G nominal corresponds to vanishing signal, for which 038 scalar correction is one. Physical N64 standing code uses 384 distinct shaped frequencies across the two programs plus support controls, exceeding a 256 but fitting a 516-tooth source. Initial full-grid frequency support is finite and larger bandwidth can reopen noise routes. Complete wall energy remains open.',tested=rows)
if __name__=='__main__':main()
