"""Concrete radix-two frequency encoder with shared optical translations.

Each butterfly level frequency-demultiplexes by one index bit, translates the
high rail by a fixed offset, mixes the coincident carriers on one 50:50 port,
then translates that rail back. Valence is independent of the number of pairs.
"""
from math import pi,ceil,sqrt,log2
import numpy as np
from bs_modes import relative,record
from bounded_stress import map_vectors
from nyquist import prep,estimate
from temporal_depletion import one_layer
from distribute import EU


def stages(n,levels):
    for l in range(levels):
        h=2**l
        low=np.array([k for k in range(n) if (k&h)==0]);high=low+h
        phase=np.exp(-2j*pi*(low%h)/(2*h))
        yield low,high,phase


def apply_linear(x,m,levels,eta,level_db,balance=False):
    n=x.shape[-1];work=x.copy().astype(complex);s=np.sqrt(eta);a=10**(-level_db/20)
    for lo,hi,t in stages(n,levels):
        low=work[...,lo]*(s if balance else 1);high=work[...,hi]*s*t
        work[...,lo]=a*(low+high)/sqrt(2)*(s if balance else 1)
        work[...,hi]=a*s*(low-high)/sqrt(2)
    e=m-n
    if e:
        ang=pi*(np.arange(e)+.5)/(2*e)
        shifted=work[...,:e]*np.cos(ang)*s;work[...,:e]*=np.sin(ang)
        work=np.concatenate([work,shifted],axis=-1)
    return work


def construct(n,m,L,eta,ldb,balanced=False):
    E=apply_linear(np.eye(n),m,L,eta,ldb,balanced).T
    rms=np.linalg.norm(E)/np.sqrt(n);A=E/rms
    return E,A,float(-20*np.log10(rms))


def crest(A):
    m,n=A.shape;D=512*n
    # A general encoder's columns need not be translates, so evaluate in
    # chunks to avoid allocating every trigonometric sample for every column.
    top=-1.;hot=None
    for start in range(0,D,1024):
        sample=np.arange(start,min(D,start+1024))
        t=np.exp(2j*pi*sample[:,None]*np.arange(m)[None,:]/D)@A
        row=abs(t).sum(axis=1);idx=np.argmax(row)
        if row[idx]>top:top=float(row[idx]);hot=np.exp(-1j*np.angle(t[idx]))
    lip=2*pi*np.linalg.norm(A,2)*sqrt(n*np.sum((np.arange(m)-(m-1)/2)**2))
    return top**2,(top+lip/(2*D))**2,hot


def simulate(n,m,levels,b,cap,k,eta,ldb,case,balanced=False,epi=1.,eshift=1.,life=17):
    E,A,loss=construct(n,m,levels,eta,ldb,balanced)
    lo,up,xh=crest(A);peak=xh if case=='code_worst' else np.ones(n)
    rg=np.random.default_rng(n*61+20);cm=np.max(abs(peak.imag))>1e-8
    w=map_vectors(peak,peak,rg,cm);v=map_vectors(peak,peak,rg,cm)
    x=rg.normal(size=(5,n))+1j*rg.normal(size=(5,n));x=np.vstack([x,peak])
    x/=np.maximum(1,np.maximum.reduce([np.max(abs(t),axis=1) for t in (x,x@w.T,x@w.T@v.T)]))[:,None]
    a=prep(w,A,b,cap,k,True,loss);d=prep(v,A,b,cap,k,True,loss)
    pre=max(1.,a['greq']/100,d['greq']/100)
    y,_,r=one_layer(a,x@A.T,pre,epi,life,'weight');z,_,s=one_layer(d,y@A.T,pre,epi,life,'weight')
    tr=x@w.T@v.T;encsh=2*levels+(m>n);rr=.99*10**(-1.1/10);groups=ceil(n/b)
    # Constant strong translator controls reusable across changing W; emit
    # one useful output every 40ps if the encoder serves a filled pipeline.
    # 8 travelling 40ps slices represent the minimum material guide flight.
    fullwarm=encsh*eshift*(1-rr)*1000/(.25*n*n)
    cold17=encsh*eshift*(8+(17-8)*(1-rr))/17*1000/(.25*n*n)
    idle=fullwarm*groups
    base=(estimate(a,pre,epi,life,r,x,y)+estimate(d,pre,epi,life,s,y,z))*1000/(2*n*n)
    return dict(n=n,internal_bins=m,butterfly_levels=levels,group_size=2**levels,shift_efficiency=eta,
        fixed_uniform_loss_db_per_level=ldb,balanced_low_rail=balanced,case=case,epi=epi,shift_pi2_pj=eshift,
        rms_coder_loss_db=loss,coder_condition=float(np.linalg.cond(E)),minimum_transmission=float(min(np.linalg.svd(E,compute_uv=False))**2),
        public_peak_ideal=float(np.max(abs(tr))),relative_pair_regular=relative(z[:-1],tr[:-1]),
        relative_bounded_peak=relative(z[-1],tr[-1]),encoded_continuous_crest_power_upper=up,
        max_per_native_amp_db=float(10*np.log10(max(pre,a['greq']/pre,d['greq']/pre))),
        useful_per_mixer_visit=n*n/groups,signal_banks=groups,pump_teeth=cap,raw_mix_span_thz=(cap+m-2)*.025,
        passive_interleavers=2*levels,pair_combining_couplers=levels,static_spectral_phase_plates=levels,
        fixed_extra_taper_couplers=m-n,frequency_shifters=encsh,
        largest_translation_ghz=(n if m>n else (2**(levels-1) if levels else 0))*25,
        partial_main_fj_mac=base,additional_translator_warm_fj_mac=fullwarm,
        additional_translator_cold17_fj_mac=cold17,additional_cw_idle_single_serial_core_fj_mac=idle,
        best_partial_full_utilization_fj_mac=base+fullwarm,nonlinear_guide_parts_unrolled_including_encoder=groups+encsh)


def r27():
    data=[]
    for n,b in ((16,2),(32,3),(64,2)):
        for L,ratio,eta,loss,esh in ((0,1.,1.,0.,0.),(2,1.,.98,.08,1.),(int(log2(n)),1.,.98,.08,1.),
             (int(log2(n)),1.25,.98,.08,1.),(int(log2(n)),1.25,.90,.12,1.),
             (int(log2(n)),1.,.71,.12,11.44)):
            m=int(n*ratio);cap=m*b+16
            for case in ('constant','code_worst'):
                data.append(simulate(n,m,L,b,cap,1.65,eta,loss,case,eshift=esh))
    record(27,parent=26,name='Fixed frequency-translating radix-two hardware for crest-limited encoding',
      hypothesis='Implement the claimed N→M input mixer with shared physical frequency translations instead of a free arbitrary unitary. A regular radix-two butterfly needs only two uniform-frequency translators per level, two bit-selective interleavers, a balanced coupler and a fixed twiddle mask.',
      construction='At level l, separate input frequencies by bit l. Shift the high rail down by 2^l pitches so every target pair becomes the same carrier, apply twiddle phases and one spatial 50:50 coupler, then shift the high output up and interleave. Internal bit reversal only reorders public coordinates and is absorbed by W upstream; no frequency permuter is needed. Optional raised-cosine redundancy splits edge residues into an extra band using one further common translator. Compute actual lossy E. Its pseudoinverse programs W E⁺, and nullspace freedom optimizes supplies without extra optical masks.',
      falsifier='Evaluate measured-component sensitivities on a complete bounded native two-stage cascade: low-arm attenuation is optional and channel imbalance alters the matrix conditioning, not merely common insertion. Count all translators, couplers, high-index twiddles, peak shift, spectral extent and nominal steady fixed-pump top-up, including cold startup and idle CW cost when a serial main guide accepts only one input per G row slots. Brighter unencoded signals enter the first translator, whose loaded nonlinear waveforms are an additional required validation.',
      constraints='An ideal 1 pJ π/2 or a 11.44 pJ/40ps sensitivity are separate translator drives. Archive reports 71% single-idler SiN ring using 138+148 mW and 21 µW data, not simultaneous 64-channel bright translation. Restoring true external fields requires all intermediate static masks, pump and data filtering and phase matching. 0.08–0.12 dB uniform routing loss per butterfly level is assumed; interleaver thermal/heater/DC costs are absent. As an alternative to the proposed chain, Lu et al. experimentally implemented d=3 frequency DFTs and numerically optimized d≤10 using three QFP components; at d=64 their displayed d−1-harmonic pattern would involve 1.575 THz at 25 GHz spacing, an extrapolation.',
      sources=['https://arxiv.org/abs/2201.10973','https://par.nsf.gov/servlets/purl/10347252'],tested=data)
if __name__=='__main__':r27()
