"""Optimize distinct lifetimes of the programmed BS comb and its single fixed
reference over a train of changing arbitrary matrices, including pump loading.
"""
import numpy as np
from math import ceil, log, sqrt, pi
from bs_blocks import matrices
from bs_maps import grid,phys,program
from bs_modes import BRIGHTNESS,PHOTON_FJ,relative,record
from parametric import adversaries

L=.0212
LEFT=437.
GUIDE_DB=.8*100*L
ALPHA=.8*100*np.log(10)/10
LEFF=-np.expm1(-ALPHA*L)/ALPHA
GAMMA_LEFF=LEFT*LEFF
MEASURED_MATERIAL_EPI2=pi/(2*GAMMA_LEFF)*40.
INDICE=4.04
GUIDE_DELAY_PS=L*INDICE/299792458*1e12
RETURN_DB=.8


def block(w,b,iskirt,c,its,guidedb,x):
    m,n=w.shape;g=grid(n,b,'coarse_output');sigs=np.array([np.linalg.norm(w[i:i+b],2) for i in range(0,m,b)])
    split=sigs**2/np.sum(sigs**2)
    # 0.5 dB ingress, 0.5 dB collection/reindex beyond guide propagation.
    gain=np.sum(sigs**2)/(c*c*10**(-(1.+guidedb)/10))
    areas=[];peak=[];cons=[];h=np.empty_like(w);util=[]
    for j,frac in enumerate(split):
        rows=w[j*b:(j+1)*b]
        tar=np.zeros((b,n));tar[:len(rows)]=rows*c/sigs[j]
        p,hsel,powall=program(tar,g,iskirt,its)
        k,_=phys(p,g,iskirt)
        u,s,v=np.linalg.svd(k,full_matrices=False);full=(u*np.sin(s))@v
        h[j*b:(j+1)*b]=hsel[:len(rows)]*sqrt(gain*frac*10**(-(1+guidedb)/10))
        areas.append(np.linalg.norm(p)/(pi/2))
        spec=np.fft.fft(p,n=8*len(p))
        peak.append(float(max(abs(spec)**2)/np.vdot(p,p).real))
        # Fractional distributed loss changes the exact pump demand; emitted
        # photon count is evaluated just before output absorption, conservatively.
        cons.append(BRIGHTNESS*frac*10**(-.5/10)*np.sum(abs(x@full.T)**2,axis=1)*PHOTON_FJ/1000)
        util.append(np.linalg.norm(hsel[:len(rows)])**2/powall)
    return h,dict(area=np.array(areas),peak=np.array(peak),cons=np.array(cons),gain=gain,util=float(min(util)))


def budgets(z,m,n,epi,guidedb,life,mode,which,return_db=.8):
    G=len(z['area']);H=min(G,ceil(GUIDE_DELAY_PS/40))
    k=np.asarray(z['area'])*epi/2; lw=10**(-(guidedb+return_db)/10)*.99
    # A fixed reference can survive different matrices; cold and constant
    # throughput are distinct even when a shaped mask is fresh every vector.
    lr=10**(-(guidedb+return_db)/10)*.99
    refs=G*life
    fw=(1+(life-1)*(1-lw))/life
    fr=(H+(refs-H)*(1-lr))/refs if mode=='cold' else 1-lr
    # E_weight_j E_reference=k_j². A common fixed E_ref minimizes the
    # aggregate electrically supplied energy on the two lifetimes.
    r=sqrt(fw*np.sum(k*k)/(G*fr))
    w=k*k/r
    consumed=z['cons']; av=np.mean(consumed[:,:17],axis=1);worst=np.max(consumed,axis=1)
    # Ignore any gain recovered on the other, amplified pump. Sensitivity uses
    # the native photon energy for both controls near the data carrier.
    dw=av if which=='weight' else np.zeros(G);dr=av if which=='reference' else np.zeros(G)
    # Net useful coupled optical top-ups clip residual after charged photons.
    if life==1: we=w
    else:we=(w+(life-1)*(w-lw*np.maximum(0,w-dw)))/life
    warmr=r-lr*np.maximum(0,r-dr)
    re=warmr if mode!='cold' else warmr+(H/refs)*(r-warmr)
    tot=float(np.sum(we+re));factor=1000/(m*n*.25)
    amp=(1-1/z['gain'])*BRIGHTNESS*PHOTON_FJ/.121/n
    initial=BRIGHTNESS*PHOTON_FJ/.4/m
    total0=tot*factor+amp
    return dict(matrix_life=life,reference=mode,depleted_drive=which,
        reference_pj=float(r),max_mask_pj=float(w.max()),
        average_40ps_slot_max_mw=float(max(w+r)/.04),
        incoherent_sum_envelope_max_mw=float(max(w*z['peak']+r)/.04),
        max_weight_PAPR=float(max(z['peak'])),max_data_load_fraction=float(max(worst/(w if which=='weight' else r))),
        partial_pump_amp_fj_mac=total0,mean_pump_fj_mac=tot*factor,amp_fj_mac=float(amp),
        isolated_add_input_source_fj_mac=float(initial),budget_remaining_after_input_to_10fj=10-total0-initial,
        circulating_reference_pulses_for_40ps_injection=H,independent_shape_slots_if_reused=G,
        weight_return_survival=float(lw),reference_return_survival=float(lr),aggregate_physical_weight_energy_pj=float(sum(w)),
        balanced_launch_both_fresh_pump_only_fj_mac=float(2*sum(k)*factor))


def run(n,m,b,skirt,c,epi,guidedb,its=6):
    w,v=matrices(n,m,26112603);x=adversaries(w,26112605)
    h,a=block(w,b,skirt,c,its,guidedb,x);z,d=block(v,b,skirt,c,its,guidedb,x@h.T)
    return dict(n=n,m=m,b=b,skirt='all' if not np.isfinite(skirt) else skirt,c=c,
        epi2_pj=epi,guide_propagation_db=guidedb,pair_basis_error=relative(z@h,v@w),
        pair_independent_error=relative(x[:17]@h.T@z.T,x[:17]@w.T@v.T),max_required_gain_db=float(10*np.log10(max(a['gain'],d['gain']))),
        full_raw_band_thz=(max(n,m)*(b+1)-2)*.025,write_teeth=b*max(n,m),
        minimum_selected_idler_fraction=min(a['util'],d['util']),
        all_first_layer_budgets=[budgets(a,m,n,epi,guidedb,life,mode,which) for life in (1,17)
                                 for mode in ('cold','steady_reference') for which in ('weight','reference')])


def r11():
    rows=[run(n,m,b,skirt,c,epi,loss) for n,m,b in ((24,48,3),(48,24,3),(64,64,3),(96,96,1),(128,128,1))
          for skirt,c,epi,loss in ((.5,.55,MEASURED_MATERIAL_EPI2,GUIDE_DB),(.5,.75,MEASURED_MATERIAL_EPI2,GUIDE_DB),
          (np.inf,.55,MEASURED_MATERIAL_EPI2,GUIDE_DB),(.5,.75,1.,.3),(.5,.75,.3,.3))]
    record(11,parent=7,name='Reference-resident Bragg-scattering multiplier usable across changing arbitrary W',
        hypothesis='The fixed Bragg-scattering reference is independent of every matrix mask. Keep it in a phase-stable single-guide loop across row blocks and across fresh matrices. Drive it harder than the fresh shape, minimizing Σ E_w+f E_r at constant sqrt(E_w E_r).',
        construction='Native x enters each row block on a contiguous grid, coarse idlers are optically reindexed, and a common reference never changes. Every guide block programs a fully independent B×N weight. A serial schedule with one mixer requires phase-correct data taps, row storage and a reindexer; the unrolled equivalent needs G guides and separately initialized references. Separate fresh, exactly 17 columns with unchanged W, cold reference startup, and warm stationary reference that works even when W changes. Count ceil(guide-flight/40ps) different in-flight pump slices when sustaining back-to-back packets. Initial native comb source separately reported, omitted control/reindexer receives only the residual headroom.',
        falsifier='Use actual finite-grid strong sin transfer, explicitly charge loss of either consumed control, compare average and instantaneous launch to the 100 mW archival guide benchmark, bound input-aligned depletion, and impose +20 dB native gain. Successful amplitude and fresh cost without photon capacity is insufficient.',
        calibration={'source':'https://doi.org/10.1021/acsphotonics.4c02447','interpretation':'Lei et al. measured degenerate CW mixing, not this multimode BS cell. Transferring the archived gamma and loss gives a phase-matched balanced two-pump travel-wave scale for a *uniform 40 ps* packet. Strong action, spectrum, cross-polarization and normalized slope remain experimental assumptions.',
            'gamma_w_inv_m_inv':LEFT,'length_m':L,'power_loss_db_per_cm':.8,'gamma_leff_w_inv':GAMMA_LEFF,
            'balanced_total_epi2_pj_40ps':MEASURED_MATERIAL_EPI2,'traversal_ps_from_separate_ng_4p04':GUIDE_DELAY_PS,
            'pump_return_external_extra_db':RETURN_DB},
        constraints='1 dB aggregate data routing loss additional to guide loss. 60k photons per native unit; 25% pump delivery, 12.1% amp added-light efficiency, 40% native input generation. Dynamic routing/compile/library/thermal bias and collection frequency remapper unpriced. Probe and weight spectral peaks are separate from 40 ps mean; the instantaneous two-pump power can be larger if their optical envelopes interfere. Shaped and reference mode survival 99%, no credit for downshifted control amplification. Conditional fast-gamma sensitivity points at 0.3 and 1 pJ use a separate 0.3 dB guide.',
        tested=rows)
if __name__=='__main__':r11()
