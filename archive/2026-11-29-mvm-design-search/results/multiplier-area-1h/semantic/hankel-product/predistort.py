"""Gauge-balance the stored field and pre-emphasize each programmed Hankel pump through the FWM transfer."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from probe import floor
from compile import fit
from hankel_fwm_stress import KAPPA_L, ETA, phase_matched_output
from hankel_displacement_energy import DC, NF, PHOTON_PJ, SOA


def balanced_prefix(h):
    n=(h.shape[1]+1)//2
    idx=np.add.outer(np.arange(n),np.arange(n));mat=np.eye(n);old=1.;out=[]
    for i,factor in enumerate(h):
        mat=factor[idx]@mat
        target_scale=np.sqrt(n)/np.linalg.norm(mat) if i+1<len(h) else 1.
        out.append(factor*target_scale/old)
        old=target_scale
    return np.array(out)


def inverse_pump(taps,ns,reference_w,gain_fraction):
    # Project the nonlinear small-seed transfer onto the 2N-1 coefficients
    # used by all N output rows. Unaddressed FWM sidebands are counted on the output only.
    a=KAPPA_L*np.sqrt(reference_w)
    target=taps/np.linalg.norm(taps)*np.sqrt(ETA)*gain_fraction
    teeth=len(taps)
    def obj(q):
        p=np.fft.ifft(q,n=ns)*ns
        r=np.abs(p);u=a*r
        factor=np.divide(np.sinh(u),r,out=np.full_like(r,a),where=r>1e-14)
        gradient=(np.fft.fft(factor*p)/ns).real[:teeth]-target
        return (np.mean((np.cosh(u)-1)/a)-target@q),gradient
    z=minimize(obj,target/a,jac=True,method='L-BFGS-B',
               options=dict(maxiter=60,ftol=1e-15,gtol=1e-9))
    return z.x,np.linalg.norm(obj(z.x)[1])/np.linalg.norm(target)


def evaluate(programs,target,seed,signal_pj,ref_w,gain_fraction,samples_per_tooth=12,steps=28):
    n=len(target[0]);n_samples=n*samples_per_tooth
    rng=np.random.default_rng(seed+1221)
    x=rng.normal(size=(18,n))+1j*rng.normal(size=(18,n));x/=np.linalg.norm(x,axis=1,keepdims=True)
    x[-3:]=np.eye(n)[:3];x[-4]=1/np.sqrt(n)
    injected=x.copy();expected=x.copy();gens=np.random.default_rng(seed+2800)
    rail=[];per_stage=[];gain_min=[];noise_free=[];errors=[]
    # Evaluate clean and ASE-loaded returns for exactly the same inputs.
    y=np.concatenate([x,x]);streams=len(x)
    for w,h in zip(target,programs):
        h=balanced_prefix(h);norms=np.linalg.norm(h,axis=1)
        electrical=np.zeros(3);max_gain=0.;compiled=[]
        for factor,norm in zip(h,norms):
            pump,linear_error=inverse_pump(factor,n_samples,ref_w,gain_fraction)
            compiled.append(linear_error)
            waveform=np.fft.ifft(pump,n=n_samples)*n_samples
            data=np.fft.ifft(y,n=n_samples,axis=-1)*n_samples*np.sqrt(signal_pj/40)
            raw,res=phase_matched_output(np.broadcast_to(waveform,data.shape),data,np.sqrt(ref_w),steps)
            if res>3e-5: raise ArithmeticError(f'RK photon balance residual {res}')
            selected=np.fft.fft(raw,axis=-1)[:,:n]/n_samples*10**(-1./20)
            g=(norm/(np.sqrt(ETA)*gain_fraction))*10**(1./20)
            power_gain=g*g
            max_gain=max(max_gain,10*np.log10(power_gain))
            electrical[0]+=40*np.dot(pump,pump)/.25
            electrical[1]+=48*ref_w/.40
            electrical[2]+=max(0.,power_gain-1)*40*np.sum(abs(selected[streams:])**2,axis=1).mean()/SOA
            y=selected*g/np.sqrt(signal_pj/40)
            ase_photons=.5*NF*max(0.,power_gain-1)
            noise=(gens.normal(size=(streams,n))+1j*gens.normal(size=(streams,n)))*np.sqrt(
                ase_photons*PHOTON_PJ/(2*signal_pj))
            y[streams:]+=noise
        ref=injected@w.T
        gain_min.append(float(np.min(20*np.log10(abs(np.sum(y[:streams]*ref.conj(),axis=1)/np.sum(abs(ref)**2,axis=1))))))
        per_stage.append(dict(peak_commanded_gain_db=float(max_gain),max_weak_transfer_fit_error=float(max(compiled))))
        # Report ideal DC conversion factors explicitly. No field correction on the test vectors.
        rail.append(dict(weight_fj_mac=electrical[0]/DC*1000/n**2,reference_fj_mac=electrical[1]/DC*1000/n**2,
                         amp_fj_mac=electrical[2]/DC*1000/n**2,core_fj_mac=electrical.sum()/DC*1000/n**2))
        expected=expected@w.T
        noise_free.append(float(np.linalg.norm(y[:streams]-expected)/np.linalg.norm(expected)))
        errors.append(float(np.linalg.norm(y[streams:]-expected)/np.linalg.norm(expected)))
        injected=y[:streams].copy()
    return dict(rails=rail,stages=per_stage,min_clean_local_projected_gain_db=gain_min,
                ideal_gain_noiseless_single_and_pair_rms=noise_free,
                ideal_gain_ase_single_and_pair_rms=errors,
                pair_one_hot_ase_rms=float(np.linalg.norm(y[-3:]-expected[-3:])/np.linalg.norm(expected[-3:])))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--width',type=int,default=32);p.add_argument('--depth',type=int,default=24)
    p.add_argument('--seed',type=int,default=117);p.add_argument('--iters',type=int,default=110)
    p.add_argument('--reference-w',type=float,default=.075);p.add_argument('--power-scale',type=float,default=1.)
    p.add_argument('--gain-fraction',type=float,default=1.)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();n=a.width;h=a.depth;assert h%2==0
    w=np.random.default_rng(a.seed).normal(size=(2,n,n));w/=np.linalg.norm(w,axis=2,keepdims=True)
    fits=[fit(mat,h,a.seed+701+b,a.iters,continuation=True) for b,mat in enumerate(w)]
    v=evaluate([r[0] for r in fits],w,a.seed,.008*n*a.power_scale,a.reference_w,a.gain_fraction)
    q=dict(settings={k:v for k,v in vars(a).items() if k!='out'},area_nominal_mm2=floor('nominal',550.)['area_mm2'],
           fits=[r[1] for r in fits],**v,scope='Two arbitrary dense real W; complex inputs, same native field scale. One received factor and fixed reference per visit. Limited pump spectrum solved per layer; allocated 1 dB after each generated band. Fixed per-visit commanded gains, SOA efficiency and ASE applied. No per-tooth correction or test-vector gain. Assumes calibrated timed gain on two physical gain sites, neglected dynamic compression, FWM vacuum noise, broadband dispersion, SPM/XPM and sideband leakage. No local stored masks, so fresh and repeated W pay the same optical pulses; external calibration time/power not included.')
    a.out.write_text(json.dumps(q,indent=2,allow_nan=False)+'\n')
    print(q['ideal_gain_ase_single_and_pair_rms'],q['rails'],flush=True)
