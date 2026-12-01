"""Composite coherent Bragg rotations for direct use of raw optical weights."""
from functools import lru_cache
from math import ceil,pi
import numpy as np
from scipy.optimize import least_squares
from bs_modes import BRIGHTNESS,PHOTON_FJ,relative,record
from raw_passive_bound import complete,eff,raw_targets
from bs_maps import nullres
from parametric import adversaries
from stationary_ref import MEASURED_MATERIAL_EPI2,GUIDE_DB


def response(s,theta,p):
    # Conjugate-reversed phases ensure a common real conversion quadrature.
    phases=[*p,0.,*(-np.asarray(p)[::-1])]
    a=np.ones(np.shape(s),complex);b=np.zeros(np.shape(s),complex)
    co=np.cos(theta*s);si=np.sin(theta*s)
    for phi in phases:
        a,b=co*a-1j*np.exp(-1j*phi)*si*b,co*b-1j*np.exp(1j*phi)*si*a
    h=1j*b
    assert np.max(abs(h.imag))<1.e-10
    return h.real


@lru_cache(128)
def design(stages,c,limit,table='opt'):
    if stages==1:
        return c,[],1.
    if table=='analytic':
        # 3-pulse sequence cancels the cubic Taylor term analytically.
        return 7*c/6,[np.arccos(-13/14)],-1.
    s=np.linspace(.001,limit,108);tar=np.minimum(.995,c*s)
    # A generic offline design, invariant to the supplied W. Linear slope at
    # zero is penalized separately, avoiding a fit optimized only on large s.
    def cost(x,sg):
        theta=x[0];ph=x[1:]
        slopes=sg*theta*(1+2*sum(np.cos(ph)))
        return np.r_[sg*response(s,theta,ph)-tar,2*(slopes-c),.006*theta*stages]
    rng=np.random.default_rng(60321+stages)
    best=None
    for j in range(10):
        sg=(-1.)**(j%2)
        x=np.r_[rng.uniform(.2,1.1),rng.uniform(-pi,pi,(stages-1)//2)]
        ans=least_squares(cost,x,args=(sg,),bounds=(np.r_[.015,np.full((stages-1)//2,-2*pi)],np.r_[2.25,np.full((stages-1)//2,2*pi)]),max_nfev=200,ftol=1.e-8)
        if best is None or ans.cost<best[0]:best=(ans.cost,ans.x,sg)
    return float(best[1][0]),list(best[1][1:]),best[2]


def targets(n,m,kind):
    if kind!='nearly_constant':return raw_targets(n,m,kind,26112603)
    w,v=raw_targets(n,m,'dense',26112603)
    def make(z):
        z=np.ones_like(z)+.014*z
        return z/np.linalg.norm(z,axis=1,keepdims=True)
    return make(w),make(v)


def screen(n,m,b,skirt,c,kind,stages,limit,table,epi,loss,return_extra=.4):
    w,v=targets(n,m,kind);a=complete(w,b,skirt,None);d=complete(v,b,skirt,None)
    theta,ph,sg=design(stages,c,limit,table)
    F=lambda s:sg*response(s,theta,ph)/c
    h=eff(a,F);z=eff(d,F)
    x=adversaries(w,26112605)
    g1=ceil(m/b)*10**((1+loss+(stages-1)*(loss+return_extra))/10)/c**2
    g2=ceil(n/b)*10**((1+loss+(stages-1)*(loss+return_extra))/10)/c**2
    # Internal phase changes apply only to the programmed weight or the fixed
    # reference, while preserving both data and all idler bands coherently.
    # Here the same two pump packets are available each loop. No fresh masks
    # are charged on internal visits. Depletion is not modeled in this file.
    surv=.99*10**(-(loss+return_extra)/10)
    units=sum(np.linalg.norm(q['pump']) for q in a)*theta/(pi/2)
    within=1+(stages-1)*(1-surv)
    pump=epi*units*1000/.25/(m*n)
    amp=(1-1/g1)*BRIGHTNESS*PHOTON_FJ/.121/n
    held=(1+16*(1-.99*10**(-(loss+.8)/10)))/17
    # Continuous longitudinal phase sections require an integrated coupling
    # angle stages*theta at fixed full-guide length, hence higher pump power,
    # but incur just one guide propagation and no inter-pass attenuation.
    shoot_g=ceil(m/b)*10**((1+loss)/10)/c**2
    noise=(g1-1)*np.linalg.norm(z)**2+(g2-1)*n
    return dict(n=n,m=m,b=b,skirt='all' if not np.isfinite(skirt) else skirt,c=c,kind=kind,stages=stages,
        envelope_training_limit=limit,phase_design=table,theta_per_visit=theta,phases=[float(y) for y in ph],common_output_sign=sg,
        epi2_pj=epi,guide_loss_db=loss,single_basis=relative(h,w),two_stage_basis=relative(z@h,v@w),
        independent_columns=relative(x[:17]@h.T@z.T,x[:17]@w.T@v.T),physical_null=nullres(z@h,v@w),
        max_input_singular_value=max(max(q['s']) for q in a+d),
        repeated_guide_peak_gain_db=float(10*np.log10(max(g1,g2))),
        repeated_guide_two_stage_equivalent_complex_noise=float(np.sqrt(noise/(n*BRIGHTNESS))),
        repeated_raw_fresh_pump_amp_fj_mac=float(pump*within+amp),
        repeated_sameW17_pump_amp_fj_mac=float(pump*(held+(stages-1)*(1-surv))+amp),
        one_pass_segmented_guide_gain_db=float(10*np.log10(shoot_g)),
        segmented_raw_fresh_pump_amp_fj_mac=float(pump*stages+(1-1/shoot_g)*BRIGHTNESS*PHOTON_FJ/.121/n),
        total_physical_visits_per_vector=ceil(m/b)*stages,raw_weight_programs_per_vector=ceil(m/b),
        distinct_weight_teeth=n*b,internal_phase_boundaries=stages-1)


def r13():
    rows=[screen(n,m,b,skirt,c,kind,l,U,table,epi,loss) for n,m,b in ((16,24,2),(32,32,3),(64,64,3))
          for kind in ('dense','nearly_rank_one','nearly_constant','complex_dense') for skirt in (0.,.75,np.inf)
          for c,l,U,table,epi,loss in ((.65,1,2.,'direct',1.,.3),(.65,3,2.,'analytic',1.,.3),(.65,3,2.,'opt',1.,.3),
             (.65,5,2.,'opt',1.,.3),(.65,7,3.,'opt',MEASURED_MATERIAL_EPI2,GUIDE_DB))]
    record(13,parent=12,name='Phase-only composite Bragg scattering for uncompiled optical weight combs',
        hypothesis='Repeatedly mix the same raw W comb and reference while changing only their relative scalar phase. Compose sin/cos Schmidt rotations to suppress nonlinearity without upstream SVD-based predistortion or data-dependent fitting.',
        construction='One unfiltered BS guide with coherent signal and idler return on 1,3,5 or 7 visits. All paths use a symmetric pretabulated phase string, calibrated over a scalar singular range prior to seeing W. Three visits admit an analytic cubic-canceling phase arccos(−13/14) and reversed sign. Another option longitudinally segments one guide with the same phase string; at a fixed guide length integrated pump action scales with the number of equal sections. Native output uses the same terminal reindexer for coarse idlers. A constant 1/G input splitter works across all arbitrary matrices.',
        falsifier='Directly compute every complete dense basis transfer for unrelated train and test matrices plus highly coherent nearly constant full-rank inputs; no W-specific fit. If rare aligned modes dominate or loss/cost of multiple visits invalidates gain, reject. Track gate-free, leaky and ideal internal idler selection, two-stage deterministic and minimum amplifier noise. Compare to the exact family-specific passivity bound in 012.',
        constraints='A composite requires coherence over all internally emitted bins, including idlers discarded only after the last pass; finite matrix assumes no extra signal ghosts. Register exact same pump shape within one fresh W as physical reuse with 0.4 dB external per return plus guide loss. Held-W compare 17 unrelated X columns, only one extra 0.8 dB complete return between matrices; post-conversion pump depletion and phase cross-modulation are missing, so energy figures are lower-bound rail estimates. Material Eπ/2=8.19 pJ or hypothetical 1 pJ; 25% source, 12.1% amp efficiency, 60k photons/unit. Row readouts, routing and storage unpriced. Strong RMS at one W cannot certify universality.',tested=rows)
if __name__=='__main__':r13()
