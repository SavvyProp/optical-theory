"""Independent Manley–Rowe, phase-sensitive gain, and scalar-head SHG normalization checks."""
import json
import numpy as np
from scipy.integrate import solve_ivp
from same_mode_head import kernel,dimensions
from tile_packet import HERE


def main():
    rng=np.random.default_rng(3712345);s0=rng.normal(size=58)+1j*rng.normal(size=58);p0=rng.normal(size=58)*.5+1j*rng.normal(size=58)*.5
    s=s0.copy();p=p0.copy();kernel(len(s),s,p,96)
    def ode(_,v):
        E,P=v;return [P*E.conjugate(),-.5*E*E]
    maxerr=0.
    for i in range(12):
        v=solve_ivp(ode,[0,1],[s0[i],p0[i]],rtol=1e-12,atol=1e-14,method='DOP853').y[:,-1];maxerr=max(maxerr,float(np.max(abs(v-[s[i],p[i]]))))
    norm=float(np.max(abs((abs(s)**2+2*abs(p)**2)-(abs(s0)**2+2*abs(p0)**2))));eps=1e-5
    a=np.array([eps,1j*eps,eps,eps+0j],complex);b=np.array([.7,.7,0.,0.],complex);kernel(4,a,b,64)
    weak_real=a[0].real/eps;weak_imag=a[1].imag/eps;weak_shg=abs(b[2])**2/(eps**4/4)
    assert maxerr<1e-7 and norm<1e-6 and abs(weak_real-np.exp(.7))<1e-7 and abs(weak_imag-np.exp(-.7))<1e-7 and abs(weak_shg-1.)<1e-8
    H=dimensions(1.15,.6,.33,4.5,.992);expected=H['eta_Wcm2']/4
    (HERE/'same-mode-head-kernel.json').write_text(json.dumps(dict(seed=3712345,scipy_max_abs_error=maxerr,manley_rowe_max_abs_defect=norm,
      real_weak_field_gain=weak_real,imag_weak_field_gain=weak_imag,weak_SHG_normalization=weak_shg,scalar_SFG_normalized_W_cm2=H['eta_Wcm2'],
      equivalent_SHG_same_mode_W_cm2=expected,provenance='Small-signal degenerate output energy = slope * E_low^2 with high field evolution -E_low_normalized^2/2. Nondegenerate SFG gives four times as much high power at equal separate input powers.'),indent=1))
if __name__=='__main__':main()
