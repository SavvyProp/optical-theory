"""Physical 17-column weight/reference storage through loaded BS mixing.
A fixed coupler coherently injects into the returned pump. Data-dependent
orthogonal spectral fields persist unless an explicitly modeled filter removes them.
"""
from math import pi,sqrt,ceil
import numpy as np
from bs_blocks import matrices
from composite import targets
from temporal_depletion import prep,solve
from distribute import EU
from bs_modes import relative,record

RETREF=.99*10**(-1.1/10)


def phase(z):return np.exp(1j*np.angle(z))


def cavity(old,raw,after,policy,survival,filtering,ids=None):
    # Separate filter on old output. For a reference, monochromatic output
    # filtering is inexpensive; a weight-matched whole-mode projector is a
    # different part from a static spectral aperture.
    if filtering=='aperture':
        s=np.fft.fft(after);keep=np.zeros_like(s);keep[ids]=s[ids];after=np.fft.ifft(keep)
    z=np.vdot(raw,after)/np.vdot(raw,raw)
    if filtering=='mode':after=z*raw
    theta=1-survival; r=np.sqrt(survival*(1-theta))
    cal=z if policy=='oracle_scalar' else 1.
    inj=(1-r*cal)/np.sqrt(theta)
    energy=float(abs(inj)**2*np.mean(abs(raw)**2))
    return r*after+np.sqrt(theta)*inj*raw,energy,float(abs(z)**2)


def one_stage(programs,inputs,epi,life,spend,policy,weight_filter,weight_external_db,pre,reference_heads=8):
    T=len(inputs);m,n=programs[0]['H'].shape;b=programs[0]['info']['b'];cap=programs[0]['info']['cap'];G=ceil(m/b)
    groupdel=(cap-n*b)//2
    Hheads=min(reference_heads,T*G); rw=.99*10**(-(.3+weight_external_db)/10)
    fw=(1+(life-1)*(1-rw))/life;fr=1-RETREF
    k2_avg=np.mean([(z[1]*epi/pi)**2 for p in programs for z in p['parts']])
    ref=sqrt(fw*k2_avg/fr)
    L=len(programs[0]['parts'][0][2]);reference_target=np.full(L,sqrt(ref),complex)
    references=[None]*Hheads;shape_state=[None]*G
    results=[];init_weight=init_ref=top_weight=top_ref=amp_e=0.;used=[]
    losses=[];invmax=0.
    for step,(prog,x) in enumerate(zip(programs,inputs)):
        if life==1:shape_state=[None]*G
        out=[];S=prog['H'];xp=np.fft.ifft(x*np.exp(-1j*prog['beta']),n=L)*L
        post=prog['greq']/pre
        exit_trans=10**(-prog['info']['loss_db']/10)/prog['intrans']
        for j,(frac,norm,pn,Ht) in enumerate(prog['parts']):
            head=(step*G+j)%Hheads;wi=(norm*epi/pi)**2/ref;raw=sqrt(wi)*pn/norm
            if shape_state[j] is None:wp=raw;init_weight+=wi
            else:wp=shape_state[j]
            if references[head] is None:qp=reference_target;init_ref+=ref
            else:qp=references[head]
            d=sqrt(EU*frac*prog['intrans']*pre)*xp
            if spend=='weight':
                a,wd,rd,inv,_=solve(abs(d),abs(wp),abs(qp),pi/epi)
                iph=phase(d)*phase(wp)*np.conj(phase(qp))
            else:
                a,rd,wd,inv,_=solve(abs(d),abs(qp),abs(wp),pi/epi)
                iph=phase(d)*phase(wp)*phase(qp)
            invmax=max(invmax,inv)
            nr=min(b,m-j*b);ids=(n-1)+np.arange(nr)*n
            native=np.fft.fft(a*iph)[ids]/L*sqrt(post*exit_trans/EU)*np.exp(-1j*prog['alpha'][j*b:j*b+nr])
            out.extend(native)
            actualw=wd*phase(wp);actualq=rd*phase(qp)
            # Cache only when another scheduled use exists; no end-of-run
            # top-up or reclaim is charged for masks/reference left in storage.
            if life>1 and step+1<T:
                physical_ids=np.arange(-groupdel,cap-groupdel)%L
                shape_state[j],e,zm=cavity(wp,raw,actualw,policy,rw,weight_filter,physical_ids)
                top_weight+=e
            else:zm=float(abs(np.vdot(raw,actualw)/np.vdot(raw,raw))**2)
            if step*G+j+Hheads<T*G:
                references[head],e,rm=cavity(qp,reference_target,actualq,policy,RETREF,'mode')
                top_ref+=e
            else:rm=float(abs(np.mean(actualq))**2/ref)
            used.append((zm,rm));losses.append(float(np.mean(a*a)))
        out=np.array(out);results.append(out)
        amp_e+=EU*((pre-1)*np.vdot(x,x).real+(1-1/post)*np.vdot(out,out).real)/.121
    total=1000/(T*n*m)
    startup=init_ref/.25*total
    return np.array(results),dict(guide_visits=G*T,numerical_max_invariant=invmax,active_weight_slots=G if life>1 else 0,
        reference_heads=Hheads,shaped_teeth=n*b,mask_programs=T*G if life==1 else G,
        min_matched_weight_energy=float(np.min(np.array(used)[:,0])),min_matched_reference_energy=float(np.min(np.array(used)[:,1])),
        mean_matched_weight_energy=float(np.mean(np.array(used)[:,0])),mean_matched_reference_energy=float(np.mean(np.array(used)[:,1])),
        peak_transfer_pj_per_visit=max(losses),fresh_shape_wall_fj_mac=init_weight/.25*total,
        topup_shape_wall_fj_mac=top_weight/.25*total,reference_startup_fj_mac=startup,
        reference_topup_fj_mac=top_ref/.25*total,coherent_amp_electrical_fj_mac=amp_e*total,
        partial_freshstart_fj_mac=(init_weight+init_ref+top_weight+top_ref)/.25*total+amp_e*total,
        reference_initial_energy_per_slice_pj=ref,pre_gain=pre,individual_amplifiers_max_db=10*np.log10(max(pre,max(p['greq']/pre for p in programs))),
        spectral_filter=weight_filter,weight_return_power=rw,ref_return_power=RETREF)


def run(n,b,cap,k,epi,life,spend,policy,wfilter,delay,stress=False,changing=False):
    T=17;arr=[];arr2=[];W=[];V=[]
    seeds=range(T) if changing else [0]
    for i in seeds:
        w,v=matrices(n,n,26112603+13*i)
        arr.append(prep(w,b,cap,k,'none',22));arr2.append(prep(v,b,cap,k,'none',22));W.append(w);V.append(v)
    if not changing:arr*=T;arr2*=T;W*=T;V*=T
    rng=np.random.default_rng(973)
    x=rng.uniform(-1,1,(T,n))+1j*rng.uniform(-1,1,(T,n));x/=np.maximum(1,abs(x))
    if stress:x[T//2]=1
    pre=max(1,max(p['greq'] for p in arr+arr2)/100)
    y,a=one_stage(arr,x,epi,life,spend,policy,wfilter,delay,pre)
    z,d=one_stage(arr2,y,epi,life,spend,policy,wfilter,delay,pre)
    true=np.stack([V[i]@W[i]@xx for i,xx in enumerate(x)])
    ideal=np.stack([arr2[i]['H']@arr[i]['H']@xx for i,xx in enumerate(x)])
    pe=np.linalg.norm(z-true,axis=1)/np.maximum(np.linalg.norm(true,axis=1),1.e-12)
    return dict(n=n,b=b,cap=cap,kappa=k,epi2_pj=epi,life=life,sacrificial=spend,policy=policy,
        weight_filter=wfilter,weight_external_return_db=delay,midrun_peak=stress,changing_weights=changing,
        unique_dense_matrices_per_layer=len(set(map(id,W))),first=a,second=d,independent_X_rms=relative(z,true),
        ideal_X_rms=relative(ideal,true),per_vector_error=[float(f) for f in pe],pair_partial_fj_mac=(a['partial_freshstart_fj_mac']+d['partial_freshstart_fj_mac'])/2,
        input_source_for_isolated_initial_X_fj_mac=float(1000*EU*np.sum(abs(x)**2)/(.4*T*n*n)))


def r19():
    data=[run(n,b,cap,k,epi,life,spend,policy,filt,delay,stress,changing) for n,b,cap,k in ((16,2,40,1.6),(32,3,128,1.65))
          for epi,life,spend,policy,filt,delay,stress,changing in (
          (1.,1,'weight','fixed','aperture',.8,False,True),(1.,17,'weight','fixed','aperture',.8,False,False),
          (1.,17,'weight','oracle_scalar','aperture',.8,False,False),(1.,17,'weight','oracle_scalar','mode',.8,False,False),
          (1.,17,'reference','fixed','aperture',.8,False,False),(1.,17,'weight','fixed','aperture',.8,True,False),
          (1.,17,'weight','fixed','aperture',3488.,False,False),(8.1923,17,'weight','fixed','aperture',.8,True,False))]
    record(19,parent=17,name='Closed pump-recirculation loop across a real 17-column matrix multiply, with coherent spectral distortion retained',
       hypothesis='The remaining pump optical energy overstates reusable energy when a depleted encounter changes its waveform. Close the actual weight and stationary reference loops across 17 different X columns and charge a physical coupler for reload and loss.',
       construction='Serial B-row guide, G independent W pulse masks when retained, 8 in-flight shared reference slices (40 ps slots, approx 286 ps minimum guide flight). A fixed passive critical coupling injects the intended shaped field each return. Pass only its allowed cap band in a weight aperture; all in-band pump distortions persist. The reference has a fixed single-tooth filter. Strong depleting local propagation updates both physical pump fields, and the next column uses the actual surviving fields. Schedules include 17 unique dense W pairs, 17 independent X at held W, an interior temporally aligned stress vector, or thousands of external delay turns.',
       falsifier='Compare a fixed coherent source (physically autonomous, no data measurement) with idealized data-aware scalar feedback and an expensive reprogrammable matched-mode filter upper comparison. Report every column and actual electrical buildup/refill, never assign useful MACs to repeats of the same X. Charge cold-start energy for all active reference pulses, exact post-visit loss and no final recovery credit. The single-encounter integrated survivor cannot predict 17-vector behavior.',
       accounting='Assumed dynamically gated load for cold fresh pulses charges at least full stored energy at each slot; fast load gate, controller, resonator tuning and nonlinear bandwidth are unpriced. Subsequent steady coupler uses theta=1−L so a perfect survivor is replenished at 1−L energy; spent or distorted pumps follow actual complex feedback. 0.3 dB passive guide, 0.8 dB short external return and additional 1% parasitic power loss; long path removes weight recirculation but common reference still localized. Pump wall delivery 25%, amp 12.1%; exactly observed coherent light is charged on this data trace. Finite pump noise, wavelength-dependent loss, Kerr XPM and saturation excluded.',tested=data)
if __name__=='__main__':r19()
