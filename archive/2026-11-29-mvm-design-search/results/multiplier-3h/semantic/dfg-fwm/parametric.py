"""Native two-conjugation, direct-gain DFG blocks with photon and noise audits.

K uses difference addresses in the coordinate reflected about the sum pump.
A phase-conjugating DFG singular triplet transfers sinh(sigma) and creates
spontaneous idlers, including every spectrally permitted unused coordinate.
"""
from math import ceil
import numpy as np
from scipy.linalg import block_diag
from bs_maps import grid, phys, nullres
from bs_blocks import matrices
from bs_modes import BRIGHTNESS, PHOTON_FJ, relative, record

EFF=.25
RETURN=10**(-.8/10)
S0=np.arcsinh(1.)
LP=10**(-.5/10)
PUMP_PHOTON_PJ=2*PHOTON_FJ/1000


def pack(k,g):
    p=np.empty(k.size,complex);p[g['idx']]=k
    return p


def dfg(p,g,skirt):
    k,select=phys(p,g,skirt)
    s2,v=np.linalg.eigh(k.conj().T@k);s=np.sqrt(np.maximum(s2,0))
    # Reject extreme unphysical undepleted gain while avoiding overflow.
    if s.max()>80:raise ValueError('undepleted gain overflow, incompatible with finite drive')
    sinh=np.sinh(s);f=np.ones_like(s);np.divide(sinh,s,out=f,where=s>1.e-9)
    h=(k@v*f)@v.conj().T
    return h,h[select]


def compile_block(target,g,skirt,iters):
    u,s,v=np.linalg.svd(target,full_matrices=False)
    p=pack((u*np.arcsinh(s))@v,g)
    h,hs=dfg(p,g,skirt);best=np.linalg.norm(hs-target);updates=0
    for _ in range(iters):
        delta=pack(target-hs,g)
        for step in (.5,.25,.1,.05,.01,.001,.0001):
            try: hn,sn=dfg(p+step*delta,g,skirt)
            except ValueError:continue
            e=np.linalg.norm(sn-target)
            if e<best*(1-1.e-10):
                p+=step*delta;h,hs,best=hn,sn,e;updates+=1;break
        else:break
        if best<1.e-8:break
    return p,h,hs,updates


def adversaries(w,seed):
    n=w.shape[1];r=np.random.default_rng(seed)
    _,_,v=np.linalg.svd(w,full_matrices=False)
    # Includes coordinate-phased legal inputs with |x_j|=1 plus 17 ordinary
    # independent real and complex vectors and row-exact cancellation vectors.
    align=np.exp(-1j*np.angle(np.vstack([w,v[:2]])))
    x=r.uniform(-1,1,(17,n))+1j*r.uniform(-1,1,(17,n))
    x/=np.maximum(1,np.abs(x))
    return np.vstack([x,align,np.eye(n)])


def layer(w,b,cgain,skirt,iters,pi2,layout='coarse_output',seed=73,inputs=None):
    m,n=w.shape;geom=grid(n,b,layout);sigs=np.array([np.linalg.norm(w[i:i+b],2) for i in range(0,m,b)])
    split=sigs**2/np.sum(sigs**2)
    inputs=adversaries(w,seed) if inputs is None else inputs
    H=np.empty_like(w,complex);noise=[];rawenergy=[];caps=[];emitted=[];unwanted=[];regular=[]
    for group,frac in enumerate(split):
        rows=w[group*b:(group+1)*b];target=np.zeros((b,n),complex)
        target[:len(rows)]=rows.conj()/(cgain*np.sqrt(frac)*LP)
        p,full,selected,_=compile_block(target,geom,skirt,iters);selected=selected[:len(rows)]
        H[group*b:(group+1)*b]=cgain*LP*np.sqrt(frac)*selected.conj()
        noise.append(selected.conj()@selected.T)
        pump=pi2*(np.linalg.norm(p)/S0)**2
        # Coherent data in the input rail of this branch is sqrt(frac*LP)*x.
        # Idler transfer is antilinear. Vacuum adds ||full||_F^2 pairs per packet.
        pairs=BRIGHTNESS*frac*LP*np.sum(abs(inputs.conj()@full.T)**2,axis=1)+np.linalg.norm(full)**2
        delivered=pairs*PUMP_PHOTON_PJ
        rawenergy.append(float(pump));caps.append(float(max(delivered)/pump));emitted.append(delivered)
        unwanted.append(float(1-np.linalg.norm(selected)**2/np.linalg.norm(full)**2))
        regular.append(float(np.mean(delivered[:17])/pump))
    spontaneous=cgain**2*(LP*block_diag(*noise)+np.eye(m))
    # A single flat DFG with spectral reversal conjugates the entire intermediate
    # comb. The spontaneous output due to intermediate spontaneous photons is
    # included by adding trace(Q); no silently provided noiseless conjugator.
    final_pairs=BRIGHTNESS*np.sum(abs(inputs@H.T)**2,axis=1)+np.trace(spontaneous).real
    final_loss=final_pairs*PUMP_PHOTON_PJ
    mono=pi2*(np.arcsinh(cgain)/S0)**2
    rawenergy.append(float(mono));emitted.append(final_loss);caps.append(float(max(final_loss)/mono))
    regular.append(float(np.mean(final_loss[:17])/mono))
    p=np.asarray(rawenergy);loss=np.vstack(emitted);consumed=np.mean(loss[:,:17],axis=1)
    # Residual usable in exact original pump mode can only be lower than this
    # best-case residual power. 1% separate parasitic mode loss before return.
    resident=(p+16*(p-.99*RETURN*np.maximum(0.,p-consumed)))/17
    factor=1000/(n*m*EFF)
    return H,spontaneous,dict(m=m,n=n,b=b,groups=len(split),source_addresses_per_weight=b*n,
        unit_conjugator_total_optical_pj=pi2,cgain=cgain,skirt="all" if not np.isfinite(skirt) else skirt,
        basis=relative(H,w),partial_fresh_fj_mac=float(np.sum(p)*factor),
        partial_resident17_fj_mac_lower=float(np.sum(resident)*factor),
        max_required_pump_fraction_on_legal_inputs=max(caps),
        max_required_pump_fraction_regular_avg=max(regular),
        mono_max_required_pump_fraction=caps[-1],shaped_max_required_fraction=max(caps[:-1]),
        minimum_consistent_multiplier_on_all_pump_capacities=max(1.,max(caps)),
        max_unused_idler_fraction=max(unwanted),
        single_layer_complex_noise_at_unit=float(np.sqrt(np.trace(spontaneous).real/(m*BRIGHTNESS))),
        final_mono_optical_pj=mono,shaped_pumps_total_optical_pj=float(sum(rawenergy[:-1])),
        required_added_idler_pump_photon_pj_per_unit=PUMP_PHOTON_PJ,
        amplify_optical_amplitude=True)


def screen(n,m,b,g,skirt,iters,pi2,complex_w=False,seed=26112603):
    w,v=matrices(n,m,seed)
    if complex_w:
        a,d=matrices(n,m,seed+1);w=(w+1j*a)/np.sqrt(2);v=(v+1j*d)/np.sqrt(2)
    x=adversaries(w,seed+2)
    h,q,r=layer(w,b,g,skirt,iters,pi2,inputs=x)
    z,q2,r2=layer(v,b,g,skirt,iters,pi2,inputs=x@h.T)
    qpair=z@q@z.conj().T+q2
    return dict(first=r,second=r2,complex_weights=complex_w,linear_pair=relative(z@h,v@w),
        independent_columns=relative(x[:17]@h.T@z.T,x[:17]@w.T@v.T),
        two_stage_worst_cancellation_field=max(nullres(z@h,v@w),nullres(h,w)),
        mean_equivalent_noise_at_unit=float(np.sqrt(np.trace(qpair).real/(n*BRIGHTNESS))),
        pair_max_basis_referred_noise=float(np.sqrt(np.max(np.diag(qpair).real)/BRIGHTNESS)),
        power_feasible_on_sample=bool(max(r['max_required_pump_fraction_on_legal_inputs'],r2['max_required_pump_fraction_on_legal_inputs'])<=1),
        depletion_below_ten_percent_on_sample=bool(max(r['max_required_pump_fraction_on_legal_inputs'],r2['max_required_pump_fraction_on_legal_inputs'])<=.1))


def r8():
    rows=[screen(n,m,b,g,skirt,iters,pi2,complex_w) for n,m,b in ((8,13,2),(16,8,2),(24,24,3),(32,16,3),(64,64,3))
          for g,skirt,iters,pi2,complex_w in ((1.,0.,0,.3,False),(2.,0.,0,.3,False),(3.,.4,5,.3,False),(3.,1.,5,.3,False),(3.,float('inf'),5,1.,False),(2.,0.,0,1.,True),(3.,0.,0,3.,True))]
    record(8,parent=7,name='Paired phase-conjugating DFG with native distributed gain and a common monochromatic output conjugator',
        hypothesis='Let the first pumped parametric mixer write an amplified phase-conjugate dense W block; one monochromatic pump conjugates every native row simultaneously, giving a complex-linear public map with gain restored intrinsically.',
        construction='Allocate input power across row groups by spectral norm squared; program reflected pump sums encoding conj(Wblock)/(g sqrt(fraction) loss). For a selective B×N pair, precode singular values as asinh(s). A dispersed optical reindexer packs group outputs on a mirrored native comb. A pumped uniform DFG maps row −k back to k, applies g·conj(z) and generates spontaneous idlers. Two cascaded conjugations transmit W over real or independent complex X; a single DFG would conjugate each X.',
        falsifier='Explicitly propagate all Toeplitz-generated first-stage idlers with sinh singular gain before selection; calculate spontaneous covariance for both active stages, including phase conjugation at the next MVM. Compare demanded pump photons under normal and legal aligned signed/phase inputs against the actual pumps. A result above unity is impossible under the assumed flat pump energy; ≤10% is only a necessary screening heuristic, not a loaded-gain proof.',
        assumptions='60000 photons/unit at native field, sum pump near twice the native optical frequency, 25% wall-to-delivered optical energy, 0.5 dB on ingress and interstage collection. Native reindexing, phase matching, saturation and pump loading cost unpriced. E_unit in pJ is total delivered optical energy for sinh(s)=1 under a single matched control in a three-wave mixer. Its numerical value is a sensitivity, not the same measured quantity as two-drive BS-FWM Eπ/2. Data-dependent consumption is charged in resident pump top-up with 0.8 dB return and assumed 99% in-mode overlap. Fresh means a new pump mask every vector; resident means 17 independent X columns under same W. Independent 2nd W and complex inputs are propagated through two full stages; no comparison with rank or structured W is made.',
        source='https://doi.org/10.1364/oe.21.019437 (phase conjugation vs number-conserving exchange). An arbitrary bright independently phase-matched multichannel device is not demonstrated here.',
        tested=rows)
if __name__=='__main__':r8()
