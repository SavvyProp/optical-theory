"""Mask-stationary repeated short pulses for independent or shared W reads.

Identically weighted temporal signal copies coherently recombine to one native
output. They share each pump over zero or more minor-loop returns even for a
fresh MVM. All copies together receive the original data energy.
"""
from math import ceil, log2, sqrt
import numpy as np
from bs_modes import targets, record, relative
from checkpoints import estimate
from depleted_bs import physical_inputs, process


def compare(n, copies, pi2, stride, seed=26112603, tree_db=.2, return_db=.8, bias=0.):
    w,v=targets(n,seed)
    x,r,a=physical_inputs(w,seed+2*n)
    # Ideal balanced fanout and a genuinely coherent inverse transform.
    # Excess linear loss is paid on both the input tree and output combiner.
    t=10**(-tree_db*ceil(log2(copies))/10)
    factor=sqrt(t/copies)
    y,py=process(w,x*factor,stride,pi2,bias,bias_type='isotropic')
    y/=factor
    z,pz=process(v,y*factor,stride,pi2,bias,bias_type='isotropic')
    z/=factor
    desired=x@w.T; pair=desired@v.T
    c=estimate(w,stride,pi2,split_scale=False,input_t=t,output_t=t)
    d=estimate(v,stride,pi2,split_scale=False,input_t=t,output_t=t)
    extra=c['partial_fresh_fj_mac']-c['pump_wall_fj_mac']
    # Conservatively discard the stimulated beam's photon surplus before return.
    # Short calibrated loop prices all mask-stationary reads. No further pot of
    # optical energy is credited if extracted for a different matrix.
    rho=(1-py['mean_pump_depletion_fraction'])*10**(-return_db/10)
    pump=1000*py['in_guide_pump_pj']/(.25*n*n)
    fresh=extra + pump*(1+(copies-1)*(1-rho))
    repeated=extra+pump*(1+(copies*17-1)*(1-rho))/17
    covariance=d['operator']@c['covariance']@d['operator'].T+d['covariance']
    pair_dense=relative(z[:r],pair[:r])
    pair_aligned=relative(z[r:a],pair[r:a])
    approx_noise=2*np.trace(covariance)/(np.linalg.norm(pair[:r])**2/r)
    return dict(width=n,copies=copies,pi2_pj=pi2,stride=stride,tree_excess_db_per_level=tree_db,
                input_tree_t=t, output_tree_t=t, intra_mask_return_db=return_db, seed=seed,
                fresh_partial_fj_mac=fresh, repeated17_partial_fj_mac=repeated, 
                first_dense_deterministic=relative(y[:r],desired[:r]),pair_dense_deterministic=pair_dense,
                pair_aligned_deterministic=pair_aligned,pair_complex_probe_deterministic=relative(z[a:],pair[a:]),
                approx_pair_dense_including_amp=float(sqrt(pair_dense**2+approx_noise)),
                approx_pair_aligned_including_amp=float(sqrt(pair_aligned**2+2*np.trace(covariance)/(np.linalg.norm(pair[r:a])**2/(a-r)))),
                amp_covariance_scope="Linear ideal-transform noise plus depleted deterministic signal error. Full noise propagation across a nonlinear cascade remains untested.",
                maximum_required_gain_db=max(c['gain_db_worst'],d['gain_db_worst']),
                pump_fraction_consumed=py['mean_pump_depletion_fraction'], finite_ode_residual=max(py['mr_conservation_residual'],pz['mr_conservation_residual']),
                scalar_clock_groups_per_column=copies*n, nonlinear_visits_per_column=2*copies*n,
                useful_macs_per_guide_visit=n/(2*copies), programmed_local_pump_slots=2*n,
                compute_guides_at_1gvec_s_simple=2*ceil(.320*(n*copies+1)), aux_data_delay_slots=2*copies,
                mask_bank_fresh_shaped_pump_teeth=n, one_shaped_and_one_reference_pulse_per_interaction=True,
                weak_amp_wall_fj_mac=extra, net_program_pump_wall_fj_mac_at_one_fresh_copy=pump)


def round_four():
    widths=[8,32,64,128]
    rows=[compare(n,m,e,16) for n in widths for e in (.1,.3,1.) for m in (1,2,4,8,16)]
    summary=[]
    for n in widths:
        ns=[r for r in rows if r['width']==n and r['maximum_required_gain_db']<=20]
        robust=[r for r in ns if max(r['approx_pair_dense_including_amp'],r['approx_pair_aligned_including_amp'])<=.1]
        dense=[r for r in ns if r['approx_pair_dense_including_amp']<=.1]
        summary.append(dict(width=n,eligible_strong=len(robust),eligible_dense=len(dense),
                            best_fresh_strong=min(robust,key=lambda r:r['fresh_partial_fj_mac'],default=None),
                            best_repeated_strong=min(robust,key=lambda r:r['repeated17_partial_fj_mac'],default=None),
                            best_fresh_dense=min(dense,key=lambda r:r['fresh_partial_fj_mac'],default=None)))
    record(4,parent=3,name="Mask-stationary coherent copy train with intra-vector pump return",
           hypothesis="Reuse the same physical v_j/u_j weight pulse for M temporally diluted copies of the same input. One common pump version now has M adjacent uses even in independent-W MVMs. Coherent recombination of identical weak outputs restores the original signal energy and suppresses per-copy depletion.",
           construction="Prepare M identical time bins via a splitter and delay, each with 1/sqrt(M) nominal field. For each singular triplet process all M inputs on the same mode-selective FWM read/write guide pair before changing mask, requiring one M-bin data and accumulated-output mini-loop. Per-mask short pump returns refill both controls. Combine M aligned outputs in the constructive port then apply common gain.",
           baseline="M=1 uses the same fixed W, probes, row norms, brightness, 20dB, 25GHz, 40ps and pi/2 sensitivity. All M copies jointly produce only one N²-MAC vector. Each stage now costs 2MN guide traversals. At 1 Gvector/s serialization needs more installed guides or slower rate.",
           falsifier="Require <=10% two-stage field error, including legally bounded aligned singular directions, with actual four-field depletion. Test finite-copy dispersive phase and nonideal quantum noise independently. Confirm a complete broadband pump return before a second subcopy or the cold advantage disappears.",
           assumptions="0.2 dB excess loss per side per binary-tree level; all M equal costs are considered including two data-path tree losses; scalar mode-selective BS Hamiltonian; 17 shared columns are scheduled mask-stationary with BM adjacent uses. .8 dB per pump return and 25% refill. Intrashape degradation, physical return noise, switches/controls, and arbitrary-mode realization are unpriced.",
           tested=rows,summary=summary)
if __name__=='__main__': round_four()
