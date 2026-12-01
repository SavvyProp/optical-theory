"""Per-section spontaneous photon survey for the actual accepted row pump masks.

Adjoints include independent zero-point inputs at every distributed signal
loss and phase-sensitive mixing site. This sampled probe meters selected
three-word receiver modes before the added reassembler/PSA. It is a
sensitivity for the common scalar full-system entrance variance factor.
"""
import argparse
from dataclasses import replace
import json
import numpy as np

from system_replay import HERE, archive, F, RAILS, D, N, carrier_map, masks, write_json, amplifier_candidate
from bus import construction, carrier_response, Propagator, to_time, to_spectrum
from finite import register_guide
from calibrate import adjoint, backward_program
from readout import receiver_covectors


def block_estimate(c,window,group_ids,compiled,w,qpm_group,halo=1):
    small=replace(c,samples=window.per_word)
    proto,layout,pumps=construction(small,group_ids,w,encoded_weights=compiled,qpm_group=qpm_group)
    op=Propagator(replace(c,samples=window.periods*window.per_word),proto.qpm,periods=window.periods)
    register_guide(op,layout,window.periods,window.registration)
    if window.calibration_iterations:
        pumps,_=backward_program(op,layout,pumps,carrier_response(c,qpm_group),window.calibration_iterations,window,
                                 relaxation=window.calibration_relaxation)
    q,_,_=receiver_covectors(c,window,layout,np.arange(-halo,c.rows+halo))
    q*=10**(-c.output_excess_db/20)/np.sqrt(layout['fanin'])
    t=(np.arange(op.c.samples)-window.per_word)/window.per_word
    pw=(t>=-window.pump_extension_words/2)&(t<1+window.pump_extension_words/2+window.pump_tail_words)
    comp=window.average_words if window.pump_compensation is None else window.pump_compensation
    cov=np.zeros((len(group_ids),q.shape[0],q.shape[0]),complex)
    for s in range(c.depth-1,-1,-1):
        ps=to_spectrum(np.tile(to_time(pumps[s]*comp),(1,window.periods))*pw)
        _,incoming,generated=adjoint(op,ps,q,loss_noise=True)
        cov+=generated/window.periods
        q=incoming*10**(-c.mid_loss_db/20)
    diag=np.real(np.diagonal(cov,axis1=1,axis2=2))
    return diag, np.linalg.eigvalsh(cov)[:,-1]


def evaluate(record, buses=3, halo=1):
    spec=record['spec']
    s=archive.System(**record['archive_settings'])
    fold=D//spec['m']; sparse=spec.get('mirror',False); conf=spec.get('output',{})
    from output_optics import OutputSettings, output_preemphasis
    from input_replay import evaluate as input_plan
    from schedule import plan as output_schedule
    from folding import budget
    ip=input_plan(spec['m'],slot_ps=s.slot_ps,guide_mm=s.length,half_fanout=sparse,**spec['input'])
    ps=record['output_schedule']; route=budget(8,s.slot_ps*fold,s.gate_length,s.layout)
    op=OutputSettings(fold=fold,slot_ps=s.slot_ps,**conf) if fold>1 else None
    a=0 if not op else op.anchor_offset
    natural=op is not None and op.router=='natural'
    anchors,keep=carrier_map(fold,a,sparse,spec.get('mirror_band','lower'))
    scalar=output_preemphasis(op) if op else np.ones(1)
    out=archive.output_amplifier(s,amplifier_candidate(s),spec['seed']+38)
    trim=1/out.cell.out_filter[np.arange(F)*3]
    x,stress=archive.draw_inputs(spec['seed'],spec['calls'],spec.get('challenge','dense'))
    w=archive.weight(spec['seed'],0,stress);pre=w.reshape(RAILS,D,N)
    prog=masks(fold,a,pre,out.rail_trim[:,None]*trim[None,:],scalar,
        spec.get('preemphasis_scale',1.)*(2 if sparse else 1),keep)
    window=archive.Window(per_word=out.fs,average_words=s.hold,release_start_words=s.release_start,
         calibration_iterations=s.calibration,pump_extension_words=s.pump_extend,pump_tail_words=s.pump_tail_words,
         persistent_refill=s.persistent_matrix,return_filter_halfwidth_teeth=s.return_filter_teeth,
         residual_qpm_rad_per_mm=s.qpm_drift_rad_mm,registration=s.registration,mux_taps=s.mux_taps)
    base=archive.Config(length_mm=s.length,depth=8,gain_db=s.front+s.gain-s.mask_db,
        material=s.material,brightness=s.brightness,mid_loss_db=s.mid_loss,return_db=s.source_return,
        return_field=s.matrix_coupler,reads=s.read_count,samples=out.fs,nodes=s.nodes,groups=F,calls=2,
        seed=spec['seed'])
    rows=[]
    for r in [0,3,7]:
        for o in range(fold):
            compiled=prog[r,o]
            sel=anchors[np.linspace(0,len(anchors)-1,buses).round().astype(int)]
            if natural:
                compiled=np.roll(compiled,o-a,axis=1)
                sel=sel+o-a
            slot=ps['slot_index'][r][o]
            dest_loss=ps['destination_loss_db'][r]
            if spec.get('pre_deskew_output') is not None:
                alpha=spec['pre_deskew_output'].get('amplifier_compensation',1.)
                compiled=compiled*10**((1.-alpha)*dest_loss/20)
                dest_loss=0.
            c=replace(base,output_rail=r,input_excess_db=ip['slot_input_excess_db'][slot],
                output_excess_db=s.output_excess+s.normalization_db+route['per_output_rail'][r]['demux_db']+dest_loss)
            diag,eigs=block_estimate(c,window,sel,compiled,pre[r],fold if natural else 1,halo=halo)
            rows.append(dict(destination=r,subslot=o,source_carriers=sel.tolist(),photon_diagonal=diag.tolist(),
                             largest_covariance_eigenvalues=eigs.tolist()))
    want=np.asarray([z['photon_diagonal'] for z in rows])[:,:,halo]
    total=np.sum(np.asarray([z['photon_diagonal'] for z in rows]),axis=2)
    return dict(source=spec['name'],nodes=s.nodes,number_physical_output_probes=int(want.size),halo=halo,rows=rows,
        mean_wanted_photons=float(np.mean(want)),largest_wanted_photons=float(np.max(want)),
        mean_wanted_variance_factor=1+2*float(np.mean(want)),mean_three_mode_variance_bound=1+2*float(np.mean(total)),
        largest_three_mode_variance_bound=1+2*float(np.max(total)),scalar_factor_used_in_full_replay=s.noise_factor)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('names',nargs='+');p.add_argument('--buses',type=int,default=3)
    args=p.parse_args()
    for name in args.names:
        source=next((HERE/'replay/results').glob(name))
        record=json.loads(source.read_text());dest=HERE/'replay/noise'/source.name
        write_json(dest,evaluate(record,args.buses))
