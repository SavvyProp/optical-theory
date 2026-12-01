"""Full temporal fields, generated reference/pump sidebands and self/cross Kerr phase in the folded native QND."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy import fft
from reflectors import OUT,dense,relative
from hankel_qnd import programs
from recompiled_qnd import order
from folded_qnd import grid
from statistical_qnd import fit
from balanced_bs import coupling
from subvisits import HNU_DATA

def execute(w,X,pitch,brightness,rf,gamma,correction,guards,window=4,steps0=4,echo=0,echo_noise=False,seed=0,management=None,encoding='walsh',walkoff=None):
    n=len(w)
    if np.iscomplexobj(w):
        _,a,D=programs(w.real,0);_,b,_=programs(w.imag,0)
        quant=max(abs(a).max(),abs(b).max())/(2**8-1)
        H=quant*(np.rint(a/quant)+1j*np.rint(b/quant))
    else:_,H,D=programs(w,9)
    K=2*H
    if encoding!='walsh':
        rows,cols=np.indices(w.shape);table=np.zeros((2*n-1,n),complex);table[rows+cols,cols]=w
        rates=np.arange(n) if encoding=='fourier' else np.arange(n//2)+.5
        D=np.exp(2j*np.pi*rates[:,None]*np.arange(n)/n);K=D.conj()@table.T*(1/n if encoding=='fourier' else 2/n)
        quant=max(abs(K.real).max(),abs(K.imag).max())/255;K=quant*(np.rint(K.real/quant)+1j*np.rint(K.imag/quant))
    m=len(D);sz=1<<(int(window*n)-1).bit_length();seq=order(n,'gray',0) if encoding=='walsh' else np.arange(m)
    native=(np.arange(n)-n//2)%sz;upper=(np.arange(2*n-1)-(n-1))%sz;z=np.exp(2j*np.pi*(n-1-2*(n//2))*np.arange(sz)/sz)
    qf=np.zeros((len(X),sz),complex);scale=np.sqrt(60000*HNU_DATA*1e-3*brightness);qf[:,native]=X[:,::-1]*scale/np.sqrt(2);vf=np.zeros_like(qf);vf[:,native]=X*scale/np.sqrt(2);bf=np.zeros_like(qf)
    kr,ks=coupling(pitch,1.);Rloss=.99*10**(-.8/10);loss=10**(-.5/10);Ea=np.sum(abs(K)**2)/(2*kr*kr*.25)
    ER=rf*np.sqrt(Ea/((1+(m-1)*(1-Rloss))*(1+(kr/ks)**2)/.4));R0=np.sqrt(ER);S0=kr/ks*R0
    R=np.full(len(X),R0,complex);S=np.full(len(X),S0,complex);ep=ref=gate=discard=0.;mi=0.;lr=ls=lp=0.;alloc=0.;krer=[]
    def time(v):return fft.ifft(v,axis=1)*sz
    def freq(v):return fft.fft(v,axis=1)/sz
    phys=(np.arange(-guards,n+guards)-n//2)%sz if guards>=0 else np.arange(sz)
    keep=np.zeros(sz,bool);keep[phys]=True
    conjugator_events=[];refill=0.;rng=np.random.default_rng(seed);echo_sign=1.;interface_wall=0.
    epsi=np.random.default_rng(4301).normal(size=(6,6));epsi=(epsi+epsi.T)/2;cross=np.full((6,6),2.)-np.eye(6)
    for pos,j in enumerate(seq):
        if management is not None:echo_sign=1.
        p0=K[j]/(np.sqrt(2)*kr*R0);pf=np.zeros_like(qf);pf[:,upper]=p0;ep+=np.vdot(p0,p0).real;r0=abs(R)**2;s0=abs(S)**2
        if pos:ref+=np.mean(np.maximum(0.,ER-r0*Rloss)+np.maximum(0.,S0*S0-s0*Rloss))
        else:ref+=ER+S0*S0
        R=R0*np.exp(1j*np.angle(R));S=S0*np.exp(1j*np.angle(S))
        if encoding=='walsh':
            qf[:,native]*=D[j][::-1];vf[:,native]*=D[j]
        else:
            kt=np.rint(fft.fftfreq(sz)*sz).astype(int)+n//2
            slope=2*np.pi*(j+(0.5 if encoding=='half' else 0.))/n
            fv=np.exp(-1j*slope*kt);fb=fv*np.exp(1j*slope*(n-1));qf*=fb;vf*=fv
        arr=np.stack((time(qf),time(vf),time(bf),time(pf),R[:,None]*np.ones(sz),S[:,None]*np.ones(sz)))
        kerr=.5*kr*gamma
        if correction=='waveform':
            pwr=abs(arr)**2;pwr[:3]=0.;pred=2*pwr.sum(axis=0)-pwr
        elif correction=='scalar':
            pwr=abs(arr)**2;pwr[:3]=0.;pwr=pwr.mean(axis=-1,keepdims=True);pred=2*pwr.sum(axis=0)-pwr
        else:pred=0.
        def deriv(st):
            q,v,b,p,r,s=st;G=kr*p*r.conj();F=ks*1.003*p*s*z;c=q.conj()*b;d=v*b
            out=np.stack((-G.conj()*b,F*b.conj(),G*q+F*v.conj(),-kr*r*c-ks*1.003*s.conj()*d*z.conj(),
                  kr*p*c.conj(),-ks*1.003*p.conj()*d*z.conj()))
            if kerr:
                N=abs(st)**2;field=2*N.sum(axis=0)-N-pred
                if management is not None and echo_sign<0:
                    field=field+management[0]*np.einsum('ij,jmt->imt',cross*epsi,N)
                out+=1j*echo_sign*kerr*field*st
            return out
        def power(st):return (abs(st)**2).sum(axis=0).mean(axis=1)
        initial=power(arr);steps=max(steps0,int(np.ceil(8*kr*(abs(arr)**2).sum(axis=0).max()*(.4+gamma))));
        if echo:steps=int(np.ceil(steps/(2*echo)))*(2*echo)
        dt=1/steps;alloc=max(steps,alloc)
        if walkoff is not None:
            slopes=np.array([-1.,1.,.2,.6,-.3,.8]);omega=2*np.pi*fft.fftfreq(sz)*sz*pitch*.001
            ph=slopes[:,None]*(walkoff[0]*omega[None,:]+.5*walkoff[1]*omega[None,:]**2)
            half=np.exp(-.5j*ph*dt)[:,None,:]
        for sub in range(steps):
            if walkoff is not None:arr=fft.ifft(fft.fft(arr,axis=2)*half,axis=2)
            a=deriv(arr);b1=deriv(arr+dt*a/2);c=deriv(arr+dt*b1/2);d=deriv(arr+dt*c);arr+=dt*(a+2*b1+2*c+d)/6
            if walkoff is not None:arr=fft.ifft(fft.fft(arr,axis=2)*half,axis=2)
            if echo and (2*sub+2)% (2*steps//echo)==steps//echo:
                # Track physical phase conjugation in its toggling frame. Real
                # desired coefficients keep their sign; dispersive Kerr reverses.
                echo_sign*=-1
                if management is None:conjugator_events.append(float(np.mean(2*power(arr))))
                else:
                    wave=(abs(arr)**2).mean(axis=(1,2));loss_if=1-10**(-management[1]/10)
                    interface_wall+=loss_if*(sum(wave[:3])/.121+wave[3]/.25+sum(wave[4:])/.4)*1000/n**2
                if echo_noise:
                    vac=(rng.normal(size=arr.shape)+1j*rng.normal(size=arr.shape))*np.sqrt(HNU_DATA*1e-3/2)
                    # Unity conjugate-field transfer requires sqrt(2) added
                    # vacuum in each addressed optical frequency and rail.
                    arr+=fft.ifft(vac,axis=-1)*sz
        if walkoff is not None:arr=fft.ifft(fft.fft(arr,axis=2)*np.exp(1j*ph)[:,None,:],axis=2)
        mi=max(mi,float(np.max(abs(power(arr)-initial)/initial)))
        qf,vf,bf,pf,rr,ss=[freq(v) for v in arr]
        if encoding=='walsh':qf[:,native]*=D[j][::-1];vf[:,native]*=D[j]
        else:qf*=fb.conj();vf*=fv.conj()
        gate+=1000*(1-loss)/.121/n**2*np.mean(np.sum(abs(qf)**2+abs(vf)**2+abs(bf)**2,axis=1))
        lost=np.sum(abs(qf[:,~keep])**2+abs(vf[:,~keep])**2+abs(bf[:,~keep])**2,axis=1);discard+=np.mean(lost)
        qf[:,~keep]=0;vf[:,~keep]=0;bf[:,~keep]=0;R=rr[:,0];S=ss[:,0]
        lr=max(lr,float(np.max(1-abs(R)**2/np.sum(abs(rr)**2,axis=1))));ls=max(ls,float(np.max(1-abs(S)**2/np.sum(abs(ss)**2,axis=1))))
        lp=max(lp,float(np.max(1-np.sum(abs(pf[:,upper])**2,axis=1)/np.sum(abs(pf)**2,axis=1))))
    Y=bf[:,native]/scale;term=np.mean(np.sum(abs(Y)**2,axis=1))*60000*HNU_DATA*(1-brightness)/(.121*n*n)
    opc_alpha=coupling(pitch,1.)[1];nominal_opc=np.arcsinh(1.)/opc_alpha
    peak=max(conjugator_events,default=0.)
    if conjugator_events:
        incident=max(nominal_opc,peak);refill=incident+sum(max(0.,incident-Rloss*(incident-x)) for x in conjugator_events[:-1])
    return Y,dict(managed_interface_fj_mac=interface_wall,opc_events=len(conjugator_events),largest_opc_energy_demand_pj=peak,
        cold_reused_opc_fj_mac=refill*1000/(.4*n**2),opc_nominal_incident_pj=nominal_opc,
        main_pump=ep*1000/(.25*n*n),two_references=ref*1000/(.4*n*n),all_mode_signal_gain=gate,terminal=term,
        scoped_fj_mac=(ep/.25+ref/.4)*1000/n**2+gate+term,max_R_sideband_fraction=lr,max_S_sideband_fraction=ls,
        max_program_outside_supplied_band=lp,data_signal_filter_discard_pj=discard,max_RK_steps_per_slot=alloc,total_photon_invariant=mi,
        native_input_X_hold_error=relative((qf[:,native][:,::-1]+vf[:,native])/np.sqrt(2)/scale,X),window_rolloff=max(abs(qf[:,sz//2]).max(),abs(bf[:,sz//2]).max())/scale)

def main():
    rows=[]
    for n,pitch in ((16,25.),(32,25.),(64,25.),(96,16.),(128,12.5)):
        rg=np.random.default_rng(17993+n);X=rg.uniform(-np.sqrt(3),np.sqrt(3),(4,n));ws=dense(n,261126);tar=X@ws[0].T@ws[1].T;bright=.15;rf=.35;pg=[fit(w,(pitch,rf,bright,1.,.8),2,154+n+j)[0] for j,w in enumerate(ws)]
        for gam,cal,gd,wd in [(0.,'none',n//8,4),(0.,'none',-1,8),(.01,'none',n//8,4),(.05,'scalar',n//8,4),
              (.05,'waveform',n//8,4),(.25,'waveform',n//8,4),(1.,'scalar',n//8,4),(1.,'waveform',n//8,4)]+([(.05,'waveform',-1,8)] if n<=64 else []):
            Y,A=execute(pg[0],X,pitch,bright,rf,gam,cal,gd,wd);Z,B=execute(pg[1],Y,pitch,bright,rf,gam,cal,gd,wd)
            rows.append(dict(width=n,grid=grid(n,pitch),kerr_fraction_of_nominal=gam,source_phase_precorrection=cal,packet_guard=gd,FFT_grid_factor=wd,
                signed_complex_pair_error=relative(Z,tar),single=relative(Y,X@ws[0].T),imaginary_output_ratio=np.linalg.norm(Z.imag)/np.linalg.norm(tar),
                stages=[A,B],loaded_cost=(A['scoped_fj_mac']+B['scoped_fj_mac'])/2))
        print(n,flush=True);save(rows,False)
    save(rows,True)

def save(rows,done):
    d=dict(sequence=61,timestamp_utc=datetime.now(timezone.utc).isoformat(),complete=done,parent='025/059/060',
      name='Expose generated reference sidebands and time-resolved Kerr phase in all six optical fields of the folded FWM QND',
      construction='Evolve actual complex temporal envelopes for both native input rails, native accumulating rail, programmed comb P and two reference combs R,S. Instead of holding reference carriers and guard projections artificially fixed through a guide, compute time-local phase-matched four-wave polarization on a 4N or 8N frequency window. This generates sidebands on EVERY reference and programmable field inside the guide. Between slots, filter the actual reference fields to their central tones before scalar return and account for outcoupled power. Add self-phase and twice the cross-phase terms on all six waveforms and permit no phase correction, a uniform source-power correction, or an optimistic predetermined distributed negative phase from the known initial source temporal intensity.',
      hypothesis='Conditional #059/#060 near-threshold curves might fail once nominally single-tone references acquire sidebands or unknown x drives Kerr phase. Physically attainable common-mode phase cancellation must be measured; a numerical phase correction based only on input-independent source powers cannot remove unknown evolving data/accumulator powers.',
      falsifier='Use #060 finite-load-calibrated fresh W, genuinely new held-out inputs, and two independently programmed stages with the FULL complex first-stage output feeding the next, including its unwanted quadrature. Sweep native guards, broaden FFT support and vary Kerr coefficient from 0.01× to 1× where modeled γ=κ_B/2, with physical 0.3% coupling mismatch. Track photon invariant, accumulated output Q, filtered pump/reference sideband energy and native X preservation.',
      assumptions='This is a favorable six-field envelope model, with exactly desired Bragg/pair four-wave manifolds plus broad SPM/XPM among distinguishable spatial modes; other phase-matched χ³ pathways, dispersion, group delays and actual sign filters are unmodeled. Kerr transfer is loaded classical mean field; the unloaded covariance of 059/060 remains insufficient for quantum qualification. Program/refs and all three data gain paths priced, positive optical loss when filtering references included; discarded signal guard energy is reported, not automatically restored mode by mode. A distributed cancellation waveform defined from known incident pumps is an optimistic mathematical control with unpriced hardware.',rows=rows)
    tmp=OUT/'proposal-061.tmp';tmp.write_text(json.dumps(d,indent=2)+'\n');tmp.replace(OUT/'proposal-061.json')
if __name__=='__main__':main()
