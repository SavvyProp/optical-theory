"""Place realizable pre/post amplifiers around the flat FWM operator and
budget whole-packet and instantaneous pump depletion before claiming gain.
"""
from math import ceil,pi
import numpy as np
from bs_modes import BRIGHTNESS,PHOTON_FJ,record,relative
from flat_envelope import timefield
from gauge import layer
from composite import targets
from stationary_ref import MEASURED_MATERIAL_EPI2
from parametric import adversaries

EU=BRIGHTNESS*PHOTON_FJ/1000
RET=10**(-1.1/10)*.99


def stationary(programs,epi,life):
    k=np.asarray([z[1] for z in programs])*epi/pi
    # Lifetime of reference extends to unrelated matrices. Weights have a new
    # mask each vector or 17 columns per mask. Common optical energy per slot.
    fr=1-RET;fw=(1+(life-1)*fr)/life
    ref=np.sqrt(fw*np.mean(k**2)/fr)
    return k*k/ref,float(ref)


def public(w,b,cap,kappa,method,its=30):
    h,a,data,beta=layer(w,b,cap,kappa,its,method,.6 if method!='none' else 0,True)
    alph=.5+(.3 if method!='none' else 0)
    return dict(H=h,info=a,parts=data,beta=beta,intrans=10**(-alph/10),greq=10**(a['gain_db']/10))


def loads(z,x,gpre,epi,life,spent):
    w,ref=stationary(z['parts'],epi,life)
    n=x.shape[1];kinds=[];sample=[];prog=[];refill=[]
    for j,(frac,norm,pn,Ht) in enumerate(z['parts']):
        xc=x*np.exp(-1j*z['beta'])
        xf=np.fft.ifft(xc,n=len(pn),axis=1)*len(pn)
        sf=EU*frac*z['intrans']*gpre
        energy=sf*np.mean(abs(xf)**2*(abs(Ht)**2),axis=1)
        wdist=w[j]*abs(pn)**2/norm**2
        charge=wdist if spent=='weight' else ref
        ratio=np.divide(abs(Ht)**2,charge,out=np.zeros_like(abs(Ht)),where=np.asarray(charge)>1.e-20)
        # At any fixed time legal complex unit-magnitude inputs may align all
        # N tones; for signed REAL x, averaging a global choice of phase yields
        # >= 2N/pi coherent amplitude at that time for some sign pattern.
        universal=sf*n*n*np.max(ratio)
        kinds.append(universal);sample.append(float(np.max(energy)/(w[j] if spent=='weight' else ref)))
        mean=float(np.mean(energy[:17]))
        want_w=mean if spent=='weight' else 0.;want_q=mean if spent=='reference' else 0.
        prog.append((w[j]+(life-1)*(w[j]-RET*max(0,w[j]-want_w)))/life)
        refill.append(ref-RET*max(0,ref-want_q))
    return dict(program_optical_pj=float(sum(prog)),reference_optical_pj=float(sum(refill)),reference_stored_pj=ref,
        max_weight_stored_pj=float(max(w)),refill_mode='steady_reference',legal_complex_instantaneous_max=float(max(kinds)),
        legal_real_sign_instantaneous_lower_bound=float(max(kinds)*4/pi**2),
        strongest_sample_total_fraction=max(sample),reference_lifetime='stationary across all W',
        weights_life=life,sacrificial_control=spent)


def qp(z,pre,nsp):
    post=z['greq']/pre;h=z['H'];m,n=h.shape
    return nsp*((pre-1)/pre)*(h@h.conj().T)+nsp*(post-1)*np.eye(m)


def evaluate(a,d,w,v,x,pre,epi,life,spent,nf):
    n=w.shape[1];m=w.shape[0];h=a['H'];z=d['H'];nsp=10**(nf/10)/2
    p1=a['greq']/pre;p2=d['greq']/pre
    q=qp(a,pre,nsp);q2=qp(d,pre,nsp);pair=z@q@z.conj().T+q2
    var1=np.linalg.norm(h)**2;var2=np.linalg.norm(z@h)**2
    # Ensemble of independently zero-mean unit-variance input coordinates.
    amp1=1000*EU*((pre-1)*n+(1-1/p1)*var1)/.121
    amp2=1000*EU*((pre-1)*var1+(1-1/p2)*var2)/.121
    l=loads(a,x,pre,epi,life,spent);r=loads(d,x@h.T,pre,epi,life,spent)
    pump=1000*(l['program_optical_pj']+l['reference_optical_pj']+r['program_optical_pj']+r['reference_optical_pj'])/.25
    e=(pump+amp1+amp2)/(2*n*m)
    rms=float(np.sqrt(np.trace(pair).real/(BRIGHTNESS*n)))
    err=relative(z@h,v@w)
    return dict(pre_gain=pre,post_gains=[p1,p2],noise_figure_db=nf,all_amplifiers_at_most_20db=max(pre,p1,p2)<=100,
                two_stage_native_noise_rms_at_unit=rms,two_stage_deterministic=err,
                pair_expected_total_relative_rms=float(np.sqrt((np.linalg.norm(z@h-v@w)**2+np.trace(pair).real/BRIGHTNESS)/np.linalg.norm(v@w)**2)),
                pair_amp_fj_mac=(amp1+amp2)/(2*n*m),pair_pump_fj_mac=pump/(2*n*m),pair_partial_fj_mac=e,
                fresh_input_light_fj_mac_one_native_vector=1000*EU/.4/m,
                first=l,second=r,peak_native_coordinate_across_tests=float(max(np.max(abs(x@h.T)),np.max(abs(x@h.T@z.T)))))


def test(n,m,b,cap,kappa,kind,method):
    w,v=targets(n,m,kind);x=adversaries(w,341)
    a=public(w,b,cap,kappa,method);d=public(v,b,cap,kappa,method)
    pre_floor=max(1.,a['greq']/100,d['greq']/100)
    rows=[evaluate(a,d,w,v,x,pre,epi,life,spent,nf) for pre in (1.,pre_floor,max(3.,2*pre_floor))
          for epi,life,spent,nf in ((1.,1,'weight',5.),(1.,17,'weight',5.),(1.,1,'reference',5.),(1.,17,'reference',5.),
                                    (MEASURED_MATERIAL_EPI2,1,'weight',3.0103))]
    return dict(first=a['info'],second=d['info'],kind=kind,matched_geometry_epi2_material_is_optimistic=True,panel=rows)


def r16():
    rows=[test(n,m,b,cap,k,kind,code) for n,m,b,cap in ((16,24,2,64),(32,32,3,128),(64,64,3,256),(96,96,1,128))
          for k,kind,code in ((1.6,'dense','none'),(1.45,'dense','optimized'),(1.6,'nearly_constant','optimized'))]
    record(16,parent=15,name='Distributed native pre/post gain for finite-comb time-local Bragg blocks with a common stationary reference',
      hypothesis='A single terminal amplifier can exceed the per-part 20 dB ceiling once native output count is large. Put controlled gain ahead of the input splitter and the rest after filtering; balance quantum noise and replenished coherent light with physical pump headroom.',
      construction='Use the finite-crest prewarped flat FWM and optional compensated W-specific phase codes from 014–015. A phase-insensitive optical preamplifier and postamplifier restore the native field amplitude exactly at each cascade stage. The monochromatic reference remains stationary even when W changes; shaped weight energies are asymmetric to minimize replenishment. Test two independent dense W on complex X, both depleted-pump orientations, cold weights and 17 independent reused columns.',
      falsifier='A preamplifier increases peak data power incident on the mixer. In a time-local guide a legal complex input phase pattern aligns N unit components at any chosen time, so the exact maximum undepleted local photon demand can exceed available instantaneous weight or reference power while packet-integrated depletion is small. For real signed inputs, ≥(2/π)N field is attainable via sign choice averaged over the global projecting phase, giving a 4/π² lower bound on worst local power. >1 falsifies the ideal local solution at that time, without automatically proving a particular total MVM error. Next validate with depleted coupled fields.',
      accounting='Both optical boosts use n_sp=10^(NFdB/10)/2 and normally ordered added photons n_sp(G−1), with exact propagation of correlated noise and shared input covariance for independent W2W1. Width-normalized native brightness 60k photons/unit, source efficiencies matched to archive. References warm throughout all W and separate cold-source input charge. Assumed 0.3 dB nonlinear propagation, 0.5 dB routing both ends, optional .3 dB per phase coder, one .8 dB return with 99% modal survival before depletion. The 8.19 pJ case is only a material-coupling sensitivity here; its original longer guide incurs more loss. No reindexer/control wall-energy price or saturated gain is assumed.',tested=rows)
if __name__=='__main__':r16()
