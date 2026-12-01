"""Bright-input four-field validation of each frequency-translation butterfly."""
from math import pi,sqrt,ceil,log2
import numpy as np
from physical_encoder import construct,crest,stages
from nyquist import prep,estimate
from temporal_depletion import solve,one_layer
from bounded_stress import map_vectors
from distribute import EU
from bs_modes import relative,record


def shift(data,labels,epi,eta,asym):
    # Input has unit native photon field, already including preamplification.
    D=2**ceil(np.log2(max(128,8*(max(labels)-min(labels)+1))))
    ids=labels-min(labels);f=np.zeros((len(data),D),complex);f[:,ids]=data
    t=np.fft.ifft(f,axis=1)*D
    p=sqrt(epi*asym/2);q=sqrt(epi/(2*asym))
    mode=np.sqrt(EU)*abs(t);a,pr,qr,inv,ns=solve(mode,np.full(D,p),np.full(D,q),pi/epi)
    out=np.fft.fft(a*np.exp(1j*np.angle(t)),axis=1)[:,ids]/D*sqrt(eta/EU)
    # One spent and one stimulated stationary single-mode pump. Only their
    # true DC projections can be coherently re-used on another vector.
    sm=np.mean(pr,axis=1)/p;rm=np.mean(qr,axis=1)/q
    surv=.99*10**(-1.1/10);theta=1-surv
    # In a critically coupled passive injection port whose instant scalar
    # refill matches the prior output's DC component. Report this optimistic
    # energy and also data-independent fixed-source power separately.
    adapt=np.mean((1-surv*sm)**2/theta*p*p+(1-surv*rm)**2/theta*q*q)
    fixed=(1-surv)*(p*p+q*q)
    return out,dict(ideal_slot_pj=p*p+q*q,adaptive_warm_pj=float(adapt),fixed_warm_pj=float(fixed),
        min_spent_pump_mode=float(np.min(sm**2)),max_spent_total_depletion=float(np.max(np.mean(a*a,axis=1))/(p*p)),
        max_invariant=inv)


def apply(x,m,L,eta,ldb,epi,asym):
    n=x.shape[1];work=x.copy().astype(complex);stats=[];amp=10**(-ldb/20)
    for lo,hi,phase in stages(n,L):
        low=work[:,lo].copy();hi1,s=shift(work[:,hi]*phase,hi,epi,eta,asym);stats.append(s)
        upper=(low-hi1)/sqrt(2);work[:,lo]=amp*(low+hi1)/sqrt(2)
        upper,s=shift(upper,lo,epi,eta,asym);stats.append(s);work[:,hi]=amp*upper
    e=m-n
    if e:
        ang=pi*(np.arange(e)+.5)/(2*e)
        upper,s=shift(work[:,:e]*np.cos(ang),np.arange(e),epi,eta,asym);stats.append(s)
        work[:,:e]*=np.sin(ang);work=np.hstack([work,upper])
    return work,stats


def test(n,m,L,b,cap,k,eta,ldb,esh,asym,case):
    E,A,loss=construct(n,m,L,eta,ldb);_,_,hot=crest(A);peak=hot if case=='code_worst' else np.ones(n)
    rg=np.random.default_rng(n*61+20);cm=np.max(abs(peak.imag))>1e-8
    w=map_vectors(peak,peak,rg,cm);v=map_vectors(peak,peak,rg,cm)
    x=rg.normal(size=(5,n))+1j*rg.normal(size=(5,n));x=np.vstack([x,peak]);x/=np.maximum(1,np.maximum.reduce([np.max(abs(t),axis=1) for t in (x,x@w.T,x@w.T@v.T)]))[:,None]
    p=prep(w,A,b,cap,k,True,loss);q=prep(v,A,b,cap,k,True,loss)
    pre=max(1.,p['greq']/100,q['greq']/100);rms=10**(-loss/20)
    e1,ss=apply(x*sqrt(pre),m,L,eta,ldb,esh,asym)
    e1=e1/(sqrt(pre)*rms);y,_,a=one_layer(p,e1,pre,1.,17,'weight')
    e2,st=apply(y*sqrt(pre),m,L,eta,ldb,esh,asym);e2=e2/(sqrt(pre)*rms);z,_,d=one_layer(q,e2,pre,1.,17,'weight')
    truth=x@w.T@v.T
    core=(estimate(p,pre,1.,17,a,x,y)+estimate(q,pre,1.,17,d,y,z))*1000/(2*n*n)
    def extra(key):return sum(s[key] for s in ss+st)*1000/(2*.25*n*n)
    fx=extra('fixed_warm_pj');ad=extra('adaptive_warm_pj')
    return dict(n=n,m=m,L=L,B=b,cap=cap,eta_shift=eta,loss_per_level_db=ldb,eshift_pi2=esh,asymmetry=asym,case=case,
        bounded_inputs=float(max(np.max(abs(t)) for t in (x,x@w.T,truth))),
        loaded_regular=relative(z[:-1],truth[:-1]),loaded_stress=relative(z[-1],truth[-1]),
        first_encoder_error_regular=relative(e1[:-1],(x@A.T)[:-1]),first_encoder_error_stress=relative(e1[-1],(x@A.T)[-1]),
        main_guide_partial_fj_mac=core,encoder_fixed_source_warm_fj_mac=fx,encoder_oracle_scalar_warm_fj_mac=ad,
        lower_wall_fj_mac_at_full_encoder_utilization=core+ad,core_plus_fixed_warm_estimate_fj_mac=core+fx,
        first_translator_peak_consumption=max(ss[0]['max_spent_total_depletion'],st[0]['max_spent_total_depletion']),
        min_returned_translator_mode=min(s['min_spent_pump_mode'] for s in ss+st),
        max_integrator_invariant=max(s['max_invariant'] for s in ss+st),
        nonlinear_encoder_components=len(ss),max_core_gain_db=10*np.log10(max(pre,p['greq']/pre,q['greq']/pre)),
        encoded_raw_mix_span_thz=(cap+m-2)*.025)


def r28():
    data=[test(n,m,L,b,cap,1.65,eta,ldb,esh,asym,case) for n,m,L,b,cap in ((16,16,4,2,48),(32,40,5,3,136),(64,64,6,2,144),(64,80,6,2,176))
          for esh,asym,eta,ldb in ((.3,1.,.98,.08),(1.,1.,.98,.08),(1.,2.,.98,.08),(3.,2.,.98,.08),(11.44,1.,.71,.12))
          for case in ('constant','code_worst')]
    record(28,parent=27,name='Backpropagating bright-data loading through every fixed encoder frequency translator',
       hypothesis='A coded waveguide may meet the MVM field requirement only because its first frequency converter is treated as a loss-only unitary. Propagate each actual balanced or asymmetric χ³ translator on every high butterfly rail before nonlinear computation.',
       construction='Each fixed down/up frequency shifter has two single-frequency control beams. For every retarded time, propagate the bright signal, empty idler and both controls through photon-conserving BS-FWM. Remap target carriers only after full nonlinear evolution, discard unconverted/misaligned channels, mix coincident rails coherently at every butterfly and continue to the next stage. Feed actual encoded fields into the independently compiled W1 and W2 cores. External W1/W2 are condition-one matrices with prescribed unit-amplitude three-port behavior.',
       falsifier='Check the actual first unencoded translator under peak-aligned inputs; report complete bounded deterministic error, returned pump mode, actual fixed/warm and best scalar-observed replenishment power, all active nonlinear parts and spectral range. Increasing translator drive raises energy while reducing depletion; pump asymmetry at fixed product also changes the interaction. Fixed-source energy accompanying a per-column physically reinitialized pump is a sensitivity; it is not a closed-loop operation for this encoder.',
       constraints='Six or fewer butterfly levels with 2L translators plus optional expansion one. Terminal WDM filters and phase-aligned interleavers are assumed, nominal 0.08/0.12 dB per level and 98%/71% small-signal shift power transmission. Aggregate facility, thermal/DC and shifter co-polarized XPM are excluded. Global matrices remain on the same native grid. Full utilization is a further condition on the fixed-pump energy; see 027 for idle serial-core/cold startup costs.',tested=data)
if __name__=='__main__':r28()
