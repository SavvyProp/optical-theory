"""Verify independent I/Q gains, conjugate-image cancellation, and the second coupler output."""
from dataclasses import replace
import json
import numpy as np
from packed import Config,OPA,Chain,HERE
from hybrid_gain import Hybrid,HybridGain

def main():
    c=Config(modes=2,teeth=8,parallel=1,bright=1.,noise=False,vacuum=False,cap_db=30.,gain_db=14.,trim_db=0.,
             code='flat',min_samples=96,terminal_pad=200.)
    o=OPA(length_mm=4.,low_db_cm=0.,high_db_cm=0.,input_db=0.,output_db=0.,walk_ps_mm=0.,
          gdd_low_ps2_per_mm=0.,gdd_high_ps2_per_mm=0.,phase_noise_rad=0.,reference_phase_rad=0.,
          guard_ps=100.,coupling=0.,steps_per_slice=12,slices=5,prefilter_kind='none')
    ch=Chain(group=2,length_ratio=1.,high_link_db=0.,link_gdd_ps2=0.,low_delay_db_cm=0.,phase_step_rad=0.)
    h=Hybrid(coupler_db=0.,phase_rms=0.,arm_delay_fs=0.,antiphase_error_rad=0.)
    rng=np.random.default_rng(134987);e=np.eye(16).reshape(16,2,8);basis=np.concatenate([e,1j*e])*1e-8
    result=[]
    for serial in (False,True):
        y=HybridGain(c,7,o,ch,replace(h,one_pump_in_series=serial),96)
        a=np.zeros((32,2,288),complex);a[...,96:192]=np.fft.ifft(basis,n=96,axis=-1)*96
        out=y.amplify(a,None,rng)[0];target=a*10**(14/20)
        residual=np.linalg.norm(out-target)/np.linalg.norm(target)
        if residual>5e-6:raise AssertionError(residual)
        result.append(dict(shared_high_pump=serial,n_real=32,relative_full_wave_all_basis_error=residual))
    z=rng.normal(size=200)+1j*rng.normal(size=200);v=rng.normal(size=200)+1j*rng.normal(size=200)
    a,b=(z+v)/np.sqrt(2),1j*(z-v)/np.sqrt(2);r=1.5;u,w=np.cosh(r),np.sinh(r)
    aa,bb=u*a+w*a.conj(),u*b+w*b.conj()
    sout=(aa-1j*bb)/np.sqrt(2);iout=(aa+1j*bb)/np.sqrt(2)
    result.append(dict(signal_idler_canonical_max=float(np.max(abs(sout-(u*z+w*v.conj())))),
                       manley_rowe_difference_max=float(np.max(abs(abs(sout)**2-abs(iout)**2-abs(z)**2+abs(v)**2)))))
    (HERE/'hybrid-checks.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
