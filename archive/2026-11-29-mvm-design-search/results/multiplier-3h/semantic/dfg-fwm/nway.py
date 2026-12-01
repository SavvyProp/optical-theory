"""Native N-way BS-FWM eigenprojector implementation using the *actual*
pump-intensity-dependent diagonal from Oliver et al., supplemental Eq. S18.
"""
from math import pi,ceil
import numpy as np
from scipy.linalg import schur
from bs_modes import BRIGHTNESS,PHOTON_FJ,relative,record
from composite import targets
from parametric import adversaries
from stationary_ref import MEASURED_MATERIAL_EPI2

EU=BRIGHTNESS*PHOTON_FJ/1000


def eigenprogram(u):
    t,v=schur(u,output='complex')
    assert np.linalg.norm(t-np.diag(np.diag(t)))<1.e-8
    phases=np.angle(np.diag(t))%(2*pi)
    # An exact corrective global phase is one W-specific scalar on the public
    # coherent output. Choose it to minimize nonnegative pump exposure.
    areas=(phases[None,:]-phases[:,None])%(2*pi)
    areas[areas>2*pi-1e-10]=0.
    start=np.argmin(np.sum(areas,axis=1))
    order=np.argsort(areas[start])[::-1]
    return float(phases[start]),[(float(areas[start,j]),v[:,j]) for j in order if areas[start,j]>1e-10]


def cells(u,method):
    globalphi,prog=eigenprogram(u)
    result=[];comm=[]
    for theta,v in prog:
        P=np.outer(v,v.conj());density=abs(v)**2
        # ||[diag(|v|²), vv†]||_2 is the variance of this diagonal in v.
        scale=np.sqrt(max(0.,np.sum(density**3)-np.sum(density**2)**2))
        comm.append(scale)
        q=1
        if method=='strang2':q=2
        if method=='strang4':q=4
        if method=='adaptive':q=min(12,max(1,int(np.ceil(np.sqrt(theta**3*scale/.10)))))
        area=theta/q
        gen=P-1.5*np.diag(density)
        ev,vec=np.linalg.eigh(gen)
        B=(vec*np.exp(1j*area*ev))@vec.conj().T
        if method=='ideal':
            B=np.eye(len(u))+(np.exp(1j*area)-1)*P
        if method not in ('ideal','uncorrected'):
            D=np.exp(1j*.75*area*density);B=D[:,None]*B*D[None,:]
        result.extend((B,area,density,idx,q) for idx in range(q))
    return globalphi,result,comm


def stage(u,x,method,epi,loss,checkpoint=16):
    globalphi,seq,comm=cells(u,method);n=len(u)
    h=np.eye(n,dtype=complex);y=x.copy();cov=np.zeros((n,n),complex)
    input_cov=np.eye(n,dtype=complex)
    transfer=10**(-loss/10);age=0;ampl=0.;gainmax=1.;amps=0
    pump=0.;local=0.;regular=0.;dispatch=0.;nativephase=0
    worst=[]
    for j,(B,area,den,idx,q) in enumerate(seq):
        before=y;y=y@B.T
        required=EU*np.maximum(abs(y)**2-abs(before)**2,0.)
        capacity=epi*(area/pi)*den
        # Tiny capacity is physical. Ignore differences consistent with floating
        # arithmetic at an exactly dark tone to avoid a spurious infinity.
        allowed=capacity>1.e-15
        frac=required[:,allowed]/capacity[allowed]
        local=max(local,float(np.max(frac)));regular=max(regular,float(np.max(frac[:6])))
        worst.append(float(np.max(frac)))
        h=B@h
        cov=B@cov@B.conj().T*transfer
        input_cov=B@input_cov@B.conj().T*transfer
        y*=np.sqrt(transfer);age+=1
        if idx==0:dispatch+=1
        if method not in ('ideal','uncorrected'):nativephase+=1
        pump+=epi*area/pi
        if age==checkpoint or j==len(seq)-1:
            gain=transfer**(-age);gainmax=max(gainmax,gain)
            ampl+=(gain-1)*float(np.trace(input_cov).real)*EU/.121
            cov=gain*cov+1.58*(gain-1)*np.eye(n)
            input_cov*=gain;y*=np.sqrt(gain);age=0;amps+=1
    h*=np.exp(1j*globalphi);y*=np.exp(1j*globalphi)
    return h,y,cov,dict(modes=n,nonlinear_visits=len(seq),target_pump_dispatches=dispatch,
        max_commutator_norm=max(comm,default=0.),cumulative_optical_pump_pj=pump,
        distributed_amp_wall_pj_for_unit_cov=ampl,amplifiers=amps,maximum_amp_gain_db=float(10*np.log10(gainmax)),
        per_pass_power_loss_db=loss,relative_unitary_error=relative(h,u),max_demand_over_any_active_pump_tooth=local,
        max_regular_over_any_active_pump_tooth=regular,middle_pass_tooth_load_median=float(np.median(worst)) if worst else 0.,
        per_tooth_phase_planes=nativephase+(1 if nativephase else 0),common_global_phase_rad=globalphi)


def layer(w,x,method,epi,loss):
    m,n=w.shape;u,s,vh=np.linalg.svd(w,full_matrices=True)
    right,mid,rnoise,r=stage(vh,x,method,epi,loss)
    diag=np.zeros((m,n));rr=len(s);diag[np.arange(rr),np.arange(rr)]=s
    gain=max(1.,s[0]**2);atten=diag/np.sqrt(gain)
    mid=mid@diag.T
    left,y,lnoise,l=stage(u,mid,method,epi,loss)
    H=left@diag@right
    Q=left@(diag@rnoise@diag.T+1.58*(gain-1)*np.eye(m))@left.conj().T+lnoise
    # Right stack sees unit per coordinate. Left stack sees a unitary rotation
    # of diag(s²), scaling its total amplifier demand by ||W||F²/m.
    scale=np.linalg.norm(w)**2/m
    energy=r['distributed_amp_wall_pj_for_unit_cov']+l['distributed_amp_wall_pj_for_unit_cov']*scale
    energy+=(1-1/gain)*np.linalg.norm(w)**2*EU/.121
    pump=r['cumulative_optical_pump_pj']+l['cumulative_optical_pump_pj']
    visits=r['nonlinear_visits']+l['nonlinear_visits']
    frac=(1+16*(1-.99*10**(-(.8+loss)/10)))/17
    return H,y,Q,dict(n=n,m=m,right=r,left=l,cold_pump_amp_fj_mac=(pump/.25+energy)*1000/(n*m),
        ideal_sameW17_pump_amp_fj_mac=(frac*pump/.25+energy)*1000/(n*m),total_visits=visits,
        native_program_teeth=max(m,n),singular_bank_channels=rr,rank=int(np.linalg.matrix_rank(w)),
        gain_after_singular_bank_db=float(10*np.log10(gain)),direct_native_frequencies=True)


def run(n,m,kind,method,epi,loss):
    w,v=targets(n,m,kind);x=adversaries(w,106);h,y,Q,a=layer(w,x,method,epi,loss)
    z,yy,Q2,d=layer(v,y,method,epi,loss);tr=x@w.T@v.T
    qq=z@Q@z.conj().T+Q2
    return dict(n=n,m=m,kind=kind,method=method,epi2_pj=epi,guide_plus_return_db=loss,first=a,second=d,
        two_stage_deterministic=relative(z@h,v@w),ordinary_X=relative(yy[:6],tr[:6]),
        aligned_X=relative(yy[17:],tr[17:]),mean_native_noise=float(np.sqrt(np.trace(qq).real/(n*BRIGHTNESS))),
        two_stage_handoff_algebra=relative(yy,x@h.T@z.T),
        max_pump_tooth_load=max(r['max_demand_over_any_active_pump_tooth'] for p in (a,d) for r in (p['left'],p['right'])))


def r20():
    data=[run(n,m,kind,method,epi,loss) for n,m in ((6,9),(12,8),(16,16),(32,32),(64,64)) for kind in ('dense','nearly_constant')
          for method,epi,loss in (('ideal',1.,.4),('uncorrected',1.,.4),('strang1',1.,.4),('strang2',1.,.4),
                                 ('adaptive',1.,.4),('strang1',MEASURED_MATERIAL_EPI2,1.7))]
    record(20,parent=1,name='Native same-frequency N-way FWM eigenprojectors with physical pump-diagonal correction',
       hypothesis='Replace coarse-row routing by a spectrally selective N-way BS-FWM native unitary. One N-tone pump creates all pump-pair couplings. Compile a dense unitary as phased eigenprojectors, preferring delocalized eigenvectors and correcting the pump-intensity-dependent diagonal with symmetric phase screens.',
       construction='W=UΣV† even when rectangular. Real/complex Schur eigenvectors of U,V† produce N−1 or fewer nonzero rank-one phase programs per square factor, after a compensating public scalar phase. Each target eigenphase θ≥0 uses the N-way Hamiltonian θ[vv†−1.5 diag(|v|²)] derived from the measured primitive. Apply symmetric programmable per-tooth diagonal phases or refine via repeated substeps; flat-support eigenvectors have zero commutator and exact diagonal correction. The middle bank sets singular transmissions Σ/σmax and restores σmax by optical gain. Input/output frequencies directly match and inactive rectangular modes drop or enter in vacuum.',
       falsifier='Run all physical Hamiltonians on two independent dense basis matrices, with the tied diagonal present and absent and 1–12 symmetric corrections. Charge every pass, W-dependent phase plane, coherent signal restoration and finite control light. Under the claimed selective-pair topology a gain of one data photon on spectral coordinate j depletes its associated pump tooth by one, an exact necessary per-tooth Manley–Rowe test. Large fractional demand challenges the classical pump assumption even when all signal power is conserved.',
       device='Oliver et al. experimentally demonstrated three-way multiphoton scattering with 400 GHz pump spacing. Their supplemental S86 gives δω_min∝[L|β3 ΔΩ|]^(−1/2); reducing a selective threshold from 400 GHz to the 25 GHz target at fixed material and separation would require 256× the length–dispersion product. They did not measure 64-way selectivity at 25 GHz. Sample γ and loss extrapolation is from a separate AlGaAs device.',
       sources=['https://doi.org/10.1103/PhysRevResearch.7.023108','https://journals.aps.org/prresearch/supplemental/10.1103/PhysRevResearch.7.023108/Supplemental_Material.pdf','https://doi.org/10.1021/acsphotonics.4c02447'],
       constraints='A data and optical pump comb enter one selective nonlinear guide; every pair of pump tones acts only on its corresponding data pair, unlike the flat hyper-phase-matched guide. Offline dense matrix factorization and W-specific native phase/singular masks required. Checkpoint after at most 16 visits, 5 dB NF and 12.1% added light efficiency; a 1.7 dB/pass case can exceed the 20 dB amplifier limit and must be flagged. Eπ2 is used as optical energy at θ=π. Gross 17-column reuse assumes 99% in-mode and one short return and omits per-tooth depletion, therefore lower-cost values cannot be admitted when loading fails. Native input source and frontend/control omitted.',tested=data)
if __name__=='__main__':r20()
