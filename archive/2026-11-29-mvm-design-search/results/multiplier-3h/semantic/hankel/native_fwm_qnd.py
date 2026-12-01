"""True native same-carrier FWM QND SUM with a shared real reference and both actual comb pumps."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,relative
from hankel_qnd import programs
from recompiled_qnd import compile as prewarp,order,actual
from balanced_bs import coupling
from subvisits import HNU_DATA

def grid(n,pitch,guard=1):
    half=(n-1)*pitch/1000;ctr=1.5*half+guard*pitch/1000
    return dict(source_union_span_thz=2*(ctr+half),program_band_centers_relative_native_thz=[-ctr,ctr],per_band_teeth=2*n-1,source_union_addresses=4*n-2,
        includes_reference_in_upper_grid=True,spacing_ghz=pitch,per_band_span_thz=2*half)

def stage(w,X,seq,guard,pitch,rf,brightness,stiff,ret,weak,refine=1):
    beta,eta=coupling(pitch,1/stiff);n=len(w);T,H,D=programs(w,9);M=n+2*guard;J=np.arange(-guard,n+guard);I=J[:,None]+np.zeros((1,M),int)
    idif=I-J[None,:]+n-1;isu=I+J[None,:];bf=(idif>=0)&(idif<2*n-1);sf=(isu>=0)&(isu<2*n-1);idif=idif.clip(0,2*n-2);isu=isu.clip(0,2*n-2)
    Bpj=60000*HNU_DATA*1e-3;q=np.pad(X,((0,0),(guard,guard)))*np.sqrt(Bpj*brightness);a=np.zeros_like(q)
    rloss=.99*10**(-ret/10);tl=10**(-.5/10)
    Eref=rf*np.sqrt((np.sum(T*T)/beta**2+np.sum(H*H)/eta**2)/.25/((1+(len(T)-1)*(1-rloss))/.4))
    rp=np.full(len(X),np.sqrt(Eref));ppcharge=rrcharge=amp=0.;worstp=worstl=worstr=depl=inv=0.;native=guard+np.arange(n)
    for j in seq:
        d=np.ones(M);d[native]=D[j];q*=d
        if ppcharge==0:rrcharge+=Eref
        else:rrcharge+=np.mean(np.maximum(Eref-rp**2*rloss,0.))
        rp=np.sqrt(Eref)*np.sign(rp)
        p0=T[j]/(beta*np.sqrt(Eref));l0=H[j]/(eta*np.sqrt(Eref));ppcharge+=np.sum(p0*p0+l0*l0)
        p=p0[None,:].repeat(len(q),0);l=l0[None,:].repeat(len(q),0)
        def rhs(v):
            q,a,p,l,r=v;B=beta*p[:,idif]*bf*r[:,None,None];S=eta*l[:,isu]*sf*r[:,None,None]
            dq=np.einsum('bij,bi->bj',S-B,a);da=np.einsum('bij,bj->bi',S+B,q)
            cross=np.stack([np.correlate(v,u,'full')[M-n:M+n-1] for v,u in zip(a,q)])
            summ=np.stack([np.convolve(v,u)[2*guard:2*guard+2*n-1] for v,u in zip(a,q)])
            dp=-beta*r[:,None]*cross;dl=-eta*r[:,None]*summ
            dr=beta*np.sum(p*cross,axis=1)-eta*np.sum(l*summ,axis=1)
            return dq,da,dp,dl,dr
        def photon(v):q,a,p,l,r=v;return np.sum(q*q+a*a,axis=1)+np.sum(p*p+l*l,axis=1)+r*r
        state=(q,a,p,l,rp);ni=photon(state);dt=1/(4*refine)
        def inc(v,ds,s):return tuple(x+s*y for x,y in zip(v,ds))
        for _ in range(4*refine):
            aa=rhs(state);bb=rhs(inc(state,aa,dt/2));cc=rhs(inc(state,bb,dt/2));dd=rhs(inc(state,cc,dt))
            state=tuple(x+dt*(v+2*y+2*z+t)/6 for x,v,y,z,t in zip(state,aa,bb,cc,dd))
        q,a,p,l,rp=state
        inv=max(inv,float(np.max(abs(ni-photon(state))/ni)));q*=d
        worstp=max(worstp,float(np.max(np.linalg.norm(p-p0,axis=1)/max(np.linalg.norm(p0),1e-12))));worstl=max(worstl,float(np.max(np.linalg.norm(l-l0,axis=1)/max(np.linalg.norm(l0),1e-12))))
        worstr=max(worstr,float(np.max(abs(rp-np.sqrt(Eref))/np.sqrt(Eref))));depl=max(depl,float(np.max(1-rp**2/Eref)))
        amp+=np.mean(np.sum(q*q+a*a,axis=1))*(1-tl)/.121*1000/n**2
    out=a[:,native]/np.sqrt(Bpj*brightness);term=np.mean(np.sum(out*out,axis=1))*60000*HNU_DATA*max(0.,1-brightness)/(.121*n**2)
    pp=1000*ppcharge/(.25*n**2);rr=1000*rrcharge/(.4*n**2)
    return out,dict(fresh_program_fj_mac=pp,actual_fixed_reference_fj_mac=rr,signal_gain=amp,terminal=term,
        total_fj_mac=pp+rr+amp+term,fixed_ref_pj=Eref,program_shape_excursion=worstp,conjugate_program_shape_excursion=worstl,
        common_reference_amplitude_excursion=worstr,maximum_reference_depletion_fraction=depl,photon_invariant_residual=inv,
        native_input_X_error=relative(q[:,native]/np.sqrt(Bpj*brightness),X))

def main():
    rows=[]
    for n,pitch in [(16,25.),(32,25.),(48,25.),(64,20.),(96,12.5),(128,10.)]:
        seq=order(n,'gray',0);ws=dense(n,261126);raw=n//8;pg=[prewarp(w,seq,raw,1.,3)[0] for w in ws]
        mats=[actual(p,seq,raw,1.,9,True) for p in pg]
        rg=np.random.default_rng(1895+n);x=rg.uniform(-np.sqrt(3),np.sqrt(3),(4,n));tar=x@ws[0].T@ws[1].T;gg=grid(n,pitch)
        for bright,rf,stiff,ret in [(1.,1.,1.,.8),(.4,1.,1.,.8),(.15,1.,1.,.8),(.06,1.,1.,.8),(.25,.5,1.,.8),(.25,2.,1.,.8),(.25,1.,2.,.8),(.15,1.,1.,.2)]:
            Y,A=stage(pg[0],x,seq,raw,pitch,rf,bright,stiff,ret,None);Z,B=stage(pg[1],Y,seq,raw,pitch,rf,bright,stiff,ret,None)
            det=relative(Z,tar);a,_,(ap,v1,u1)=mats[0];b,_,(bp,v2,u2)=mats[1]
            # Internal attenuation B followed by conditional quantum-limited
            # terminal gain. The native QND paths are propagated at physical
            # brightness. Include the vacua from entry attenuation and output gain.
            eye=np.eye(n)/(4*60000)
            def extra(A,V):
                return (V+(1-bright)*A@eye@A.T)/bright+(1/bright-1)*eye
            prod=b@a;pp=bp@ap
            cov=prod@eye@prod.T+b@extra(a,v1)@b.T+extra(b,v2)+pp@eye@pp.T+bp@extra(ap,u1)@bp.T+extra(bp,u2)
            noise=np.sqrt(np.trace(cov)/(np.mean(abs(tar)**2)*n))
            rows.append(dict(width=n,grid=gg,internal_power=bright,reference_scaling=rf,coupling_stiffness=stiff,reference_return_db=ret,
                 guard_each_side_both=raw,mask_packets=len(seq),two_stage_finite_field=det,unloaded_gain_noise=noise,combined_proxy=np.hypot(det,noise),
                 mean_fj_mac=(A['total_fj_mac']+B['total_fj_mac'])/2,stages=[A,B]))
        print(n,flush=True)
    d=dict(sequence=58,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='024/025/055/056/057',
        name='Native-carrier dual spatial-mode FWM QND accumulator with one shared reference for both Bragg and phase-conjugating channels',
        construction='Use two distinct spatial/polarization registers q and a on EXACTLY the same native frequency grid. A single adjacent optical reference R above the carrier drives both processes. Programmable P_d around R drives Bragg scattering G_ij=κ_B P_(i−j) R* while a second independently shaped lower comb L_s around 2ν_native−ν_R drives pair creation H_ij=κ_S L_(i+j) R. Prewarp the archive-inspired Walsh-summed dense W as in 057. The computed output already occupies the native grid: one passive spatial switch can launch the next stage. All P,L,R pulses and both signal registers evolve simultaneously, including each physical pump derivative. Charge the fixed reference cold and its actual lossy scalar return between slots. Fresh P,L masks are always paid and no changing-matrix credit is inferred.',
        hypothesis='Combining both operations in χ³ can avoid the expensive final frequency translator of χ² and can place all source teeth in one practical spectral span. A common reference pays its energy once plus physical return loss and its Bragg vs pair-creation energy exchanges may partially offset, even when the two programmed pump combs are reshaped by data.',
        falsifier='Explicitly test total source span, independent P,L,R field evolution and total photon invariant for dense signed W through 128, both registers including guard modes, 9-bit prewarped masks, variable internal power and finite return losses. Include all native-quadrature ASE under .5dB inline restoration, physical input attenuation and terminal amplitude gain, and use fresh independent W in two chained stages.',
        assumptions='Selective rotating-wave model keeps only programmed Bragg and pair-creation manifolds; Kerr XPM/SPM and other intermodulation are separate falsifiers. Isolated q/a spatial modes, opposite polarization overlaps, correct signs and phase matching for both channels are unverified. Couplings use archive 46.8% telecom CW conversion with 50mW assigned to each reference duration 1/FSR, an extrapolation. Pump activation energies priced at 25% program/40% reference; equal native-frequency photon energy across ±3.25THz introduces up to ~2% energy translation uncertainty while photon-number invariance is retained. All four signal/gain paths assumed quantum-limited .5dB and 12.1% electrically; exact pump shot noise, filters, programmable sign masks, spatial switching and fixed bias are unpriced. Upper P and reference share central FREQUENCY but require distinguishable optical modes and independent amplitudes. No across-column recycling.',rows=rows)
    (OUT/'proposal-058.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
