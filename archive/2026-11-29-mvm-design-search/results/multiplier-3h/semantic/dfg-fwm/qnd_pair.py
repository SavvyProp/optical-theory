"""Simultaneous SFG beam splitting and conjugate DFG two-mode squeezing.
Use photon-normalized fields expressed in pJ at the readout frequency. The
physical sum and difference photons together have twice the readout energy.
"""
from math import sqrt,ceil,pi
import numpy as np
from bs_modes import record,relative,BRIGHTNESS
from distribute import EU,RET
from residue_time import data

RATIO=1.5; UB=EU*RATIO; ETA_A=10**(-.5/10); ETA_B=10**(-.8/10); KEEP=10**(-.5/10)


def program(w,b,kind,g,G):
    m,n=w.shape;groups=[];power=0.;oth=0;D=2**int(np.ceil(np.log2(8*(b+3)*n)));maxk=mink=0;addresses=set()
    for j in range(0,m,b):
        rows=w[j:j+b];nr=len(rows);take=n-1+n*np.arange(nr)
        p0=1/((2 if kind=='selective' else 1)*g*sqrt(G*ETA_A*ETA_B));sg=np.zeros(D,complex)
        for r,t in enumerate(take):
            for h in range(n):
                if kind=='flat_paired':
                    sg[(t-h)%D]+=p0*rows[r,h]/2;sg[(-t-h)%D]+=p0*rows[r,h]/2;addresses.update([t-h,-t-h])
                else:sg[(t-h)%D]+=p0*rows[r,h];addresses.add(t-h)
        groups.append(dict(rows=rows,S=np.fft.ifft(sg)*D,ini=p0*rows,id=take,D=D))
    return dict(w=w,b=b,kind=kind,g=g,G=G,groups=groups,addresses=addresses)


def layer(p,x,correct,life):
    w=p['w'];m,n=w.shape;g=p['g'];G=p['G'];kind=p['kind'];A=x*sqrt(UB*ETA_A);E=np.sum(abs(A)**2,axis=1);u=np.sqrt(2)*g*np.sqrt(E)
    global_sinc=np.sinc(u/pi);fac=1/global_sinc if correct=='global' else np.ones(len(x));outputs=[];shapes=[];ref=0.;fresh=0.;invariance=0.;physical_max=0.;ev_out=0.;rows_seen=0
    if correct=='global' and np.min(abs(global_sinc))<1e-5:raise ValueError('Scalar correction near zero.')
    for block in p['groups']:
        rows=block['rows'];nr=len(rows)
        if kind=='selective':
            wi=block['ini']; dot=A@wi.T; b=2*g*dot*global_sinc[:,None]
            # Exact depletion of both equal real control vectors in every row.
            f=np.divide(1-np.cos(u),E,out=np.zeros_like(E),where=E>1e-17);pf=wi[None,:,:]-dot[:,:,None]*A[:,None,:]*f[:,None,None]
            pp=np.sum(wi*wi);into=np.sum(b*b,axis=1);pr=np.sum(pf*pf,axis=(1,2));proj=abs(np.einsum('bmn,mn->b',pf,wi))**2/pp**2
        else:
            D=block['D'];s=block['S'];a=np.fft.ifft(A,n=D,axis=1)*D;u0=np.sqrt(2)*g*abs(a);sh=np.real(s*a)
            btime=2*g*np.sinc(u0/pi)*sh;fx=np.divide(1-np.cos(u0),abs(a)**2,out=np.zeros_like(u0),where=abs(a)>1e-12)
            pf=s[None,:]-np.conj(a)*sh*fx;b=np.fft.fft(btime,axis=1)[:,block['id']]/D;pp=np.mean(abs(s)**2);pr=np.mean(abs(pf)**2,axis=1)
            into=np.mean(btime*btime,axis=1);proj=abs(np.mean(pf*np.conj(s),axis=1))**2/pp**2
        invariance=max(invariance,float(np.max(abs(2*(pp-pr)-into))/(1+2*pp)))
        physical_max=max(physical_max,2*pp/.04);eff=G*fac**2
        outputs.append(b*np.sqrt(eff*ETA_B/UB)[:,None]);shapes.append(float(np.mean(proj)));fresh+=2*pp
        ref+=2*pp*(1+(life-1)*(1-RET*min(1.,np.mean(proj))))/life
        ev_out+=np.mean(np.sum(abs(b)**2,axis=1)*ETA_B*(eff-1))/RATIO/.121
        rows_seen+=nr
    y=np.hstack(outputs);loops=max(0,len(outputs)-1)
    # A native fixed frequency translator is assumed photon efficient after
    # its 0.8dB output loss; its nonlinear drive is not included here.
    retain=loops*EU*(1-KEEP)*np.mean(np.sum(abs(x)**2,axis=1))/.121
    tap=.01;detphot=tap*BRIGHTNESS*np.sum(abs(x)**2,axis=1);shot=np.divide(abs(1-u/np.tan(np.maximum(1e-12,u))),2*np.sqrt(detphot),out=np.zeros_like(u),where=detphot>0)
    return y,dict(pump_cold_delivered_pj=fresh,pump_scheduled_delivered_pj=ref,loop_amplifier_elec_pj=retain,final_amplifier_elec_pj=ev_out,
          partial_fresh_pj=fresh/.25+retain+ev_out,partial_scheduled_pj=ref/.25+retain+ev_out,max_mean_slot_mw=physical_max,
          maximum_Manley_Rowe_invariant=invariance,max_nominal_post_boost_db=float(10*np.log10(np.max(G*fac**2))),
          worst_1pct_tap_scalar_gain_shot_relative=float(max(shot)),min_single_pass_control_mode_survival=min(shapes),
          minimum_scalar_sinc=float(min(global_sinc)),universal_bound_u=float(sqrt(2)*g*sqrt(UB*ETA_A*n)))


def run(n,m,b,kind,g,G,correct,life,cas):
    w,v,x=data(n,m,1,cas);x=x.real;sc=np.maximum.reduce([np.ones(len(x)),*(np.max(abs(s),axis=1) for s in (x,x@w.T,x@w.T@v.T))]);x=x/sc[:,None]
    a=program(w,b,kind,g,G);d=program(v,b,kind,g,G);y,r=layer(a,x,correct,life);yi= y.real if kind=='selective' else y
    z,s=layer(d,yi,correct,life);truth=x@w.T@v.T;fac=1000/(2*n*m);partial=fac*(r['partial_scheduled_pj']+s['partial_scheduled_pj']);cold=fac*(r['partial_fresh_pj']+s['partial_fresh_pj']);ng=ceil(m/b);nz=ceil(n/b)
    # Both distinct physical optical pump bands, a fixed grid program per row group.
    src=max(2*len(a['addresses']),2*len(d['addresses']));span=max((max(o['addresses'])-min(o['addresses'])+o['w'].shape[1]-1)*.025 for o in (a,d))
    return dict(n=n,m=m,b=b,kind=kind,family=cas,g_per_sqrt_readout_pj=g,Gnom=G,norm_correction=correct,life=life,
         ordinary=relative(z[:-1],truth[:-1]),stress=relative(z[-1],truth[-1]),first_error=relative(y,x@w.T),
         max_imaginary_dark_field=float(np.max(abs(z.imag))),max_native_truth=float(max(np.max(abs(t)) for t in (x,x@w.T,truth))),
         cold_partial_fj_mac=cold,scheduled_partial_fj_mac=partial,first_visits=ng,first_useful_mac_per_visit=n*m/ng,
         nonlinear_sections_folded_if_dual_phase_matching=1,sections_spatially_unrolled=ng,additional_pump_mirror_and_native_translator=True,
         aggregate_source_addresses_two_bands=src,per_guide_active_signal_weight_addresses=src//2,
         largest_individual_band_first_raw_mix_span_thz=span,source_merge_per_physical_carrier='two very different optical center bands, spectra cannot be pooled',
         input_source_per_native_stage_fj_mac=EU*1000/.4/m,first=r,second=s)


def main():
    rows=[]
    for n,m,b in ((23,31,2),(32,32,3),(64,64,2),(128,128,1)):
        for cas in (('dense','ones') if n==m else ('dense',)):
            for kind in ('selective','flat_one_side','flat_paired'):
                for g,G in ((.179,16.),(.5,16.),(1.,16.),(1.,64.),(2.,16.)):
                    for correct,life in (('none',1),('none',17),('global',17)):
                        rows.append(run(n,m,b,kind,g,G,correct,life,cas))
    record(37,parent=[8,18,30],name='QND matrix row accumulator from simultaneous balanced SFG conversion and DFG squeezing with conserved real input',
      construction='Use two optical programs at the difference frequency (beam splitter) and sum frequency (two-mode squeezing) of data a and auxiliary read b. At matched photon-normalized couplings, b′=g(Sa+D a*), a′=g(−S* b+D b*), S′=−g a* b, D′=−g a b. In an isolated row subspace, matched real independent coefficients S_rj=D_rj and real data imply a=x exactly and both program copies deplete equally. Eliminating the pumps gives b_r=2g sinc(sqrt(2)g||a||) Σ_j S_rj a_j. A single scalar norm correction common to every row suffices until a sinc zero. In the fully flat guide choose instead D(t)=S(t)*, implemented by spectrally mirrored conjugate controls about one fixed read carrier. Then b(t) remains real, a(t) is exactly unchanged and b(t)=2g sinc(sqrt(2)g|a(t)|) Re[S(t)a(t)] even with all raw mixing modes and strong pump depletion. Single-sided S spectra at r−j, r=n−1+in, encode arbitrary row dots on the positive readout bins with their conjugate copies at negative r. A symmetric two-sided program shares each real row over both mirror contributions. Input retention allows one native packet to visit multiple differently weighted row groups without projecting out its signal. Optical loss in the retained loop is explicitly regenerated.',
      hypothesis='Balanced beam splitting and parametric downconversion can remove signal distortion from even a strong multiply without making the weight pump undepleted. The two distinct physical regimes have sharply different error: a truly confined row has one correctable scalar norm droop, whereas an ordinary flat guide has instantaneous time-dependent droop, substantial for coherent high crest. Independent spectral readout degrees and the full source-tooth union determine scalability.',
      falsifier='Solve exact classical depletion for both controls and all frequency products, verify 2(sum of lost normalized weight photon energy)=generated b energy, cascade two unrelated W on six bounded real columns including constant-preserving full-rank orthogonal matrices, inspect complex residual at the native output. Price cold programs and 17-column mode-matched returns plus retained input and terminal optical boosts. Compare a single measured input norm correction with no correction on selective and fully flat cases, independent of W. Test 23×31 and N32/64/128, B1–3, .179–2 per sqrt(pJ) coupling and 12/18dB nominal restoration.',
      constraints='All pump powers are photon normalized in pJ at a read carrier of 1.5× the native optical frequency: each matched sum/difference photon pair costs exactly two read-frequency photons in total. Their physical center frequencies are 2.5× and .5× native and require simultaneous phase matching in the same interaction volume and equal effective couplings. The two programs require a fixed conjugating copier/second comb and measured cross-band efficiency. All energy entries are partial; unpriced are this control-band converter, the fixed readout-to-native frequency translator, group packing and delays, 1% norm tap or its gain electronics, gain saturation, ASE, vacuum backaction and residual-mode filtering. Scalar gain noise only estimates Poisson fluctuations in an ideal optional tap. Output gain >20dB per device must either be rejected or explicitly divided and repriced. Loop terms assume a conventional loss-restoring amp on the circulating data and a fresh empty readout at every row group; alternate flat outputs are retained as energy diagnostics then dropped. Physical spectral bandwidth of the higher nonlinear harmonics/gated packet can exceed the declared first-raw-family width. This tests matched couplings and calibrated photon phases; drift needs a full coupled simulation.',tested=rows)
if __name__=='__main__':main()
