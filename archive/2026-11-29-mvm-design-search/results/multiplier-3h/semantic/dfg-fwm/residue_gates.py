"""Finite time-router aperture, slice calibration and phase skew in polyphase FWM."""
from math import pi,sqrt,ceil
import numpy as np
from residue_time import data,prep_layer,apply,sort_check
from distribute import EU,stationary
from temporal_depletion import solve
from bs_modes import relative,record


def slices(x,L,D,gate_ps,env_ps,phase_sd,delay_ps,seed):
    # Affine time skew contains a calibrated carrier phase and an independent
    # differential baseband delay at the optical comb centre. Timing window
    # is clipped symmetrically to model an explicit short-window cleanup gate.
    n=x.shape[1]; j=np.arange(n);tau=np.arange(D)/D;u=(np.arange(L)[:,None]+tau)/L
    rng=np.random.default_rng(seed);ph=rng.normal(size=L)*phase_sd;ph-=np.mean(ph)
    skew=rng.normal(size=L)*delay_ps/40;skew-=np.mean(skew)
    # A finite ideal lossless crossfade falls to cos(pi/4) at the switch instant.
    d=np.minimum(tau,1-tau)*40/L
    if gate_ps:
        g=np.cos(pi/4*(1-np.minimum(1,d/(gate_ps/2))))
    else:g=np.ones_like(d)
    if env_ps:
        w=np.sin(pi/2*np.minimum(1,40*np.minimum(u,1-u)/env_ps))
        w/=np.sqrt(np.mean(w*w))
    else:w=np.ones_like(u)
    # Block phase sensitivity refers to field phase, not RF differential delay.
    E=np.exp(2j*pi*(u[:,:,None]*j+skew[:,None,None]*(j-(n-1)/2)))
    arm=np.einsum('kdj,ij->ikd',E,x,optimize=True)
    zr=np.fft.fft(arm*w[None,:,:]*g[None,None,:]*np.exp(1j*ph)[None,:,None],axis=1)/L
    zr*=np.exp(-2j*pi*np.arange(L)[:,None]*tau/L)[None,:,:]
    return zr


def model(parent,x,params,linear_only=False):
    L=parent['L'];D=len(parent['masks'][0]['parts'][0][2]);xr=slices(x,L,D,**params)
    def apply_one(i,z,_coord,pre,eps,life,rscale):
        m,n=z['H'].shape;b=z['info']['b'];wes,ref=stationary(z['parts'],eps,life);wes/=rscale;ref*=rscale
        post=z['greq']/pre;exit_trans=10**(-z['info']['loss_db']/10)/z['intrans'];out=[];lin=[];wmodes=[];rmodes=[];ivs=[]
        for j,(frac,norm,pn,ht) in enumerate(z['parts']):
            nr=min(b,m-j*b);xf=xr[:,i];d=sqrt(EU*frac*z['intrans']*pre)*xf;wp=sqrt(wes[j])*abs(pn)/norm;q=np.full(D,sqrt(ref))
            take=n-1+n*np.arange(nr);fac=sqrt(post*exit_trans/EU);ls=np.fft.fft(ht*d,axis=1)[:,take]/D*fac;lin.append(ls)
            if linear_only:
                out.append(ls);wmodes.append(np.ones(len(x)));rmodes.append(np.ones(len(x)));ivs.append(0.);continue
            a,ww,qq,inv,_=solve(abs(d),wp,q,pi/eps);ss=a*np.exp(1j*(np.angle(d)+np.angle(pn)))
            out.append(np.fft.fft(ss,axis=1)[:,take]/D*fac);wmodes.append(abs(np.mean(ww*wp,axis=1))**2/wes[j]**2);rmodes.append(np.mean(qq,axis=1)**2/ref);ivs.append(inv)
        return np.hstack(out),np.hstack(lin),dict(max_integrator_invariant=max(ivs),worst_mode_matched_weight_energy_ratio=float(np.min(wmodes)),
              mean_regular_matched_weight_energy_ratio=float(np.mean(wmodes)),mean_regular_matched_ref_energy_ratio=float(np.mean(rmodes)))
    return apply_one


def test(n,b,L,case,epi,loss,params):
    w,v,x=data(n,n,L,case);a=prep_layer(w,b,L,1.65,16,False,loss);d=prep_layer(v,b,L,1.65,16,False,loss);pre=max(1.,a['g']/100,d['g']/100)
    s=np.eye(n,dtype=complex);basis,_,_=apply(a,s,pre,epi,17,model(a,s,params,True));pair,_,_=apply(d,basis,pre,epi,17,model(d,basis,params,True))
    y,_,r=apply(a,x,pre,epi,17,model(a,x,params));z,_,q=apply(d,y,pre,epi,17,model(d,y,params));truth=x@w.T@v.T
    D=len(a['masks'][0]['parts'][0][2]);F=slices(s,L,D,**params);K=a['K'];sf=np.fft.fft(F,axis=2)/D
    C=sf[:,:,:K].transpose(1,2,0).reshape(L*K,n);stats=np.linalg.svd(C,compute_uv=False)
    idx=np.hstack([np.arange(r,n,L) for r in range(L)]);I=np.eye(n)[idx];C2=C if n%L==0 else None
    support=sum(np.sum(abs(sf[:,i,K:])**2) for i in range(L));energy=np.sum(abs(sf)**2)
    return dict(n=n,b=b,L=L,case=case,epi=epi,params=params,small_signal_pair_basis=relative(pair.T,v@w),loaded_regular=relative(z[:-1],truth[:-1]),
         loaded_bounded=relative(z[-1],truth[-1]),captured_matrix_spectral_error=float(np.linalg.norm(C2-I,2)) if C2 is not None else None,
         min_capture_singular=float(min(stats)),max_capture_singular=float(max(stats)),out_of_stripe_K_power_fraction=float(support/energy),
         finite_port_power_for_isotropic_input=float(energy/n),max_solver_invariant=max(r['max_steps_invariant'],q['max_steps_invariant']),
         pair_partial_without_temporal_drivers_fj_mac=(r['burst_pump_amp_elec_pj']+q['burst_pump_amp_elec_pj'])*1000/(2*n*n),
         nominal_headroom_fj_per_native_frame_to_10=10*n*n-(r['burst_pump_amp_elec_pj']+q['burst_pump_amp_elec_pj'])*500)


def main():
    rows=[]
    for n,b,L0 in ((16,2,2),(32,3,4),(64,2,8)):
        for case in ('dense','ones'):
            for gp,ep,ph,ds in ((0.,0.,0.,0.),(.5,0.,0.,0.),(2.,0.,0.,0.),(5.,0.,0.,0.),(0.,2.,0.,0.),(0.,8.,0.,0.),(0.,0.,.05,0.),(0.,0.,0.,.1),(0.,0.,0.,.5),(2.,2.,.05,.1)):
                rows.append(test(n,b,L0,case,1.,.4,dict(gate_ps=gp,env_ps=ep,phase_sd=ph,delay_ps=ds,seed=498)))
    record(31,parent=30,name='Polyphase short-pulse Bragg with finite gate crossover, envelope windows and imperfect calibrated path delays',
       hypothesis='The ideal sorter depends on equal envelopes across all L time slices and on calibrated interferometer phase. A finite-band EO gate introduces weighted aperture and shifts in the retarded-time support even before any nonlinear mixing.',
       construction='Explicit ideal spatial DFT across time bins, cosine MZI cross-fades on switch transitions, optional finite raised-sine native packet edges, independent residual arm phase and path delay relative to the optical band centre. Keep the entire continuous complex short waveform at the nonlinear guide, including harmonics beyond the intended K bins. Test each actual basis response at vanishing signal before full four-field propagation through two cascade modules. A second time aperture removes echoes from incorrect switches at other times; loss and energy of that cleanup are missing additional costs.',
       falsifier='Measure out-of-stripe Fourier power, singular values of sorted capture, pair-basis and loaded errors versus 0.5–5ps switch crossover, 2–8ps outer envelope rise, 0.05rad phase and 0.1–0.5ps differential delay. For a true bounded all-ones signal the input temporal peak lies exactly on a frame boundary, so ordinary random vectors can pass while this particular valid vector fails. A 5 dB switch extinction or a picosecond switch time from another technology does not establish six-THz, low-loss, coherent flat-top routing.',
       constraints='Exact ideal time-grid orthogonality and output remapper still assumed. Native packet shaping of the source changes data mode definition; default no adaptation to known waveform. Models fractional-frequency sidelobes on the input to the mixing guide, with explicit filtering only at its output. Output temporal expansion, echo-cleanup hardware, XPM, RF waveform power and clock, finite steering span and spectrally resolved source shots remain separate. The switched power omitted outside the selected short window remains physical power. The energy results are partial and deterministic precision does not include ASE.',
       sources=['https://www.nature.com/articles/s41566-022-01044-5','https://otip.sjtu.edu.cn/publication/Journal/2023-ACSP-YonghengJiang-High-Speed%20Optical%20Mode%20Switch%20in.pdf'],tested=rows)
if __name__=='__main__':main()
