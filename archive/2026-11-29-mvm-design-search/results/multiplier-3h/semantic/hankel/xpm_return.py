"""Test explicit signal-SPM compensation and actual pump-intensity reuse across columns."""
import json
from datetime import datetime,timezone
import numpy as np
from talbot_xpm import OUT,dense,relative,compile_w
from phase_recompile import bridge
from balanced_bs import coupling
from subvisits import HNU_DATA

def prep(w,L,seed,pump_rep=8,signal_rep=4):
    ph,glob,s=compile_w(w,L,seed);n=len(w);m=2*n;nt=2**int(np.ceil(np.log2(32*m*max(pump_rep,signal_rep))))
    k=np.rint(np.fft.fftfreq(nt)*nt).astype(int)
    db=(k>=-m*signal_rep//2)&(k<m*signal_rep//2);pb=(k>=-m*pump_rep//2)&(k<m*pump_rep//2)
    ga=np.exp(-.5*(2*np.pi*k*.15/m)**2)*db
    ga/=np.sqrt(np.bincount(k%m,ga**2,minlength=m)[k%m])
    kap=2*coupling(25.,1.)[0]
    pp=[bridge(a,k,ga,pb,kap,maxiter=100) for a in ph]
    return dict(ph=ph,glob=glob,s=s,pumps=pp,k=k,db=db,pb=pb,ga=ga,kap=kap,m=m,nt=nt,signal_rep=signal_rep,pump_rep=pump_rep)

def runstage(Z,X,*,returned,guard,disp,spm_comp,spm_gap,reverse=False):
    m=Z['m'];n=m//2;nt=Z['nt'];k=Z['k'];ga=Z['ga'];kap=Z['kap'];db=Z['db']
    full=np.pad(X,((0,0),(0,n)));E=full[:,k%m]*ga;K=len(X)
    tal=np.exp(-1j*np.pi*(k%m)**2/m)
    maxp=m*Z['pump_rep']/2;maxs=m*Z['signal_rep']/2
    pmask=abs(k)<=maxp+guard if guard is not None else np.ones(nt,bool)
    pd=np.exp(1j*disp*(k/maxp)**2);sd=np.exp(1j*spm_gap*(k/maxs)**2)
    order=list(reversed(range(K))) if reverse else list(range(K))
    pumpcharge=signal=0.;max_int=0.;min_phase_mode=1.
    for recorded in Z['pumps']:
        start=np.fft.ifft(recorded)*nt
        p=start.copy();ideal=np.mean(abs(p)**2)
        for jj,b in enumerate(order):
            if jj==0 or not returned:p=start.copy();pumpcharge+=ideal
            else:
                rem=np.mean(abs(p)**2);pumpcharge+=max(0.,ideal-.99*10**(-.8/10)*rem);p*=np.sqrt(ideal/rem)
            im=np.linalg.norm(abs(p)**2-abs(start)**2)/np.linalg.norm(abs(start)**2)
            max_int=max(max_int,float(im));min_phase_mode=min(min_phase_mode,float(abs(np.vdot(p,start))**2/(np.vdot(p,p).real*np.vdot(start,start).real)))
            wave=np.fft.ifft(E[b])*nt
            I=60000*HNU_DATA*.001*abs(wave)**2
            ph_p=kap*abs(p)**2
            wave*=np.exp(1j*(ph_p+.5*kap*I))
            if spm_comp:
                if spm_gap:
                    wave=np.fft.ifft(np.fft.fft(wave)*sd)
                I2=60000*HNU_DATA*.001*abs(wave)**2
                wave*=np.exp(-.5j*kap*spm_comp*I2)
                if spm_gap:wave=np.fft.ifft(np.fft.fft(wave)*sd.conj())
            # Pump XPM from the actual signal and its own SPM. A fixed
            # calibrated pump phase undoer cancels nominal pump SPM only.
            p*=np.exp(1j*(kap*I+.5*kap*(abs(p)**2-abs(start)**2)))
            if returned:
                pp=np.fft.fft(p)/nt*pd*pmask;p=np.fft.ifft(pp)*nt
            E[b]=np.fft.fft(wave)/nt*tal*db
            signal+=60000*HNU_DATA*np.sum(abs(E[b])**2)*(1-10**(-.5/10))*(1+int(bool(spm_comp)))/.121
    Y=np.stack([np.sum(E[:,k%m==j]*ga[k%m==j],axis=1) for j in range(n)],axis=1)
    Y*=Z['s']*np.exp(1j*Z['glob'])
    term=60000*HNU_DATA*np.sum(abs(Y)**2)*(1-1/Z['s']**2)/(.121*K*n*n)
    return Y,dict(weight_pump_fj_mac=1000*pumpcharge/(.25*K*n*n),inline_gain_fj_mac=signal/(K*n*n),terminal=term,
                  min_pump_original_field_fidelity=min_phase_mode,max_useful_intensity_error=max_int,
                  total_partial=1000*pumpcharge/(.25*K*n*n)+signal/(K*n*n)+term)

def main():
    rows=[]
    for n in (8,12,16):
        ws=dense(n,261126);L=2*n+1
        pg=[prep(w,L,17225+n*41+j) for j,w in enumerate(ws)]
        rg=np.random.default_rng(n+1687);X=rg.uniform(-np.sqrt(3),np.sqrt(3),(6,n))*np.exp(1j*rg.uniform(-np.pi,np.pi,(6,n)))
        expected=X@ws[0].T@ws[1].T
        cases=[('fresh_ordinary',False,None,0.,0.,0.),('fresh_compensated',False,None,0.,1.,0.),
               ('fresh_1pct',False,None,0.,.99,0.),('fresh_5pct',False,None,0.,.95,0.),
               ('fresh_1pct_gdd',False,None,0.,.99,.15),('same_unfiltered',True,None,0.,1.,0.),
               ('same_source_guard',True,0,0.,1.,0.),('same_add16',True,16,0.,1.,0.),
               ('same_add16_gdd',True,16,.01,1.,0.),('same_add16_gdd_reverse',True,16,.01,1.,0.)]
        for label,ret,g,dp,comp,ds in cases:
            y=X;led=[]
            for Z in pg:
                y,r=runstage(Z,y,returned=ret,guard=g,disp=dp,spm_comp=comp,spm_gap=ds,reverse=label.endswith('reverse'));led.append(r)
            rows.append(dict(width=n,columns=6,scenario=label,occupied_input_pump_teeth=2*n*8-1,pump_guard_each_side=g,mask_visits=L,
                        main_guides_per_layer=1+int(bool(comp)),true_pair_error=relative(y,expected),
                        full_width_macs_per_nonlinear_visit=n*n/(L*(1+int(bool(comp)))),
                        partial_fj_mac=np.mean([r['total_partial'] for r in led]),stages=led))
        print(n,flush=True)
    d=dict(sequence=41,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='038/039/036',
       name="Compensate data self phase with a data-only opposite Kerr section and reuse the physical intensity mask across full columns",
       construction="Route the signal through the pumped XPM guide, then remove the weight pump and send only the signal through a matched negative effective self-Kerr section, e.g. dispersive cascaded SHG. For unchanged local intensity and matched coefficients, native signal self phase cancels while its desired programmed cross phase remains. A lithium-niobate channel-waveguide measurement reports sign-adjustable cascaded phase shifts (https://opg.optica.org/ol/abstract.cfm?uri=ol-19-23-1949); broadband matching to the main nonlinear segment is unverified. Process all six input columns while reusing each one optimally compiled finite physical pump. The returned pump receives the actual signal-dependent phase, experiences a finite spectral filter and optional residual dispersion, and gets scalar energy replenishment only.",
       hypothesis="A separate signal-only defocusing section could correct XPM's data nonlinearity. Even a strongly distorted pump optical phase can be reused if its *temporal intensity* remains correct; finite filtering and dispersion test whether that observable is actually preserved.",
       falsifier="Compare fresh source, ideal cancellation, 1%/5% mismatch, dispersive phase between Kerr sections, genuinely returned pulse across independently supplied columns, finite guards, and reverse chronological order. Full continuous-time finite-bin propagation uses 60k photons/unit. Measure both ordinary complex pump overlap and useful intensity distortion.",
       assumptions="Near-telecom XPM coefficient from 038 anchor only. Each nonlinear section costs its own 0.5dB compensated pass at 12.1% wall; data SPM half the cross coefficient. Weight source 25% wall, .8dB+1% return. A static inverse phase profile cancels the programmed pump's own nominal SPM on return, which itself needs a time-domain device not yet priced. Native encoder spectral copy/decoder, unknown baseline coupling, broadband sign matching, bias, data quantum noise/saturation and stored-column routing are unqualified; energy is partial. Unfiltered pump is a mathematical test of intensity preservation, not finite-band evidence.",rows=rows)
    (OUT/'proposal-041.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
