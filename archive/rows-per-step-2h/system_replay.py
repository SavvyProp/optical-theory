"""Loaded two-layer optical replay of the row-parallel 1,024-coordinate MVM.

Eight serial DFG sections on each physical path add the partial dot products
from the eight input rails. Successive slots select further signed output rows
with new weights. The complete finite optical record passes through the modeled
output collector and phase-sensitive amplifiers before entering the next MVM.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import argparse
import hashlib
import json
import multiprocessing
import os
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'eight-rail-dot-1h'
sys.path.insert(0, str(BASE))
import system as archive
from system import F, D, N, RAILS, PORT, T
from folding import budget
# The archive contains two different residence.py modules. Import its RF model
# through the package that registers the correct module search path.
archive._device_pulse(4.5,2,2,T)
from gates import field_trace

FROZEN = json.loads((BASE/'aperture-validation/901-two-word-independent.json').read_text())['system']


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False)+'\n')
    tmp.replace(path)


def gate_and_demux(s, out, route):
    gate, rf, details = archive.gating(s, out.fs)
    times, fields, _ = field_trace(s.gate_length,T+12.,group=1)
    clock = (np.arange(3*out.fs)/out.fs-1.5)*T
    cross = np.interp(clock,times,fields[0],left=0.,right=0.)
    cross = cross+1j*np.sqrt(10**(-s.gate_floor_db/10)*np.maximum(0.,1-cross**2))
    rail_transfer = np.array([cross**(r.bit_count()) for r in range(RAILS)])
    return gate*rail_transfer[None,:,:],rf+route['output_demux_fj_mac'],details


def amplifier_candidate(s):
    return archive.Candidate(loss_db=s.gain, input_gain_db=s.front,
        output_nominal_extra_db=s.output_extra_db,input_extra_db=s.input_extra_db,
        input_length_mm=s.input_amp_length,output_length_mm=s.output_amp_length,
        input_coupler=s.input_coupling,output_coupler=s.output_coupling,
        return_db=s.source_return if s.amp_return is None else s.amp_return,
        brightness=s.brightness,output_feed_loading=s.output_feed,input_feed_scale=s.input_feed,
        guard_ps=s.amp_guard,eta=s.amp_eta,terminal_pad=s.terminal_pad,preemphasis=s.terminal_equalize)


def draw_case(seed,calls,challenge):
    if not challenge.startswith('spread-'):
        return archive.draw_inputs(seed,calls,challenge)
    count=int(challenge.split('-')[1])
    if count<1 or count>N:raise ValueError("Invalid support of Householder target.")
    x,stress=archive.draw_inputs(seed,calls,'coordinate-64')
    src=stress[0]
    rng=np.random.default_rng(seed+25917)
    q=np.arange(count)
    rail=q%RAILS
    within=(11+37*(q//RAILS)+11*rail)%D
    indices=rail*D+within
    assert len(np.unique(indices))==count
    hard=np.zeros(N)
    hard[indices]=rng.choice([-1.,1.],count)*np.linalg.norm(src)/np.sqrt(count)
    return x,(src,hard,src)


def carrier_map(fold, anchor_offset=0, mirror=False, band='lower'):
    """Choose one native code carrier per conjugate pair when using the PSA mirror."""
    k = np.arange(F)
    if not mirror:
        keep = np.ones(F,dtype=bool)
    else:
        if band == 'lower':
            keep = k < F//2
        elif band == 'upper':
            keep = k >= F//2
        elif band == 'alternating':
            group = k//fold
            paired = (F-1-k)//fold
            lower_member = (k < F//2)
            # The two members of a pair make the same choice. This also
            # handles the central group of four, which straddles the mirror.
            choose_lower = (np.minimum(group,paired) % 2 == 0)
            keep = lower_member == choose_lower
        else:
            raise ValueError(f"Unknown conjugate member assignment {band}")
        np.testing.assert_array_equal(keep, ~keep[::-1])
    group_ids = np.unique(k[keep]//fold)
    return group_ids*fold+anchor_offset, keep


def masks(fold, anchor_offset, pre, trim, path_preemphasis, scale, keep):
    """Encode arbitrary real matrices, then compile rows k+offset onto anchor k."""
    result = {}
    for r in range(RAILS):
        tiles = pre[r].reshape(D, RAILS, D).transpose(1,0,2)
        encoded = (PORT @ tiles) @ PORT.T
        encoded[:, ~keep, :] = 0.
        for o in range(fold):
            result[r,o] = np.roll(encoded*trim[r,None,:,None],anchor_offset-o,
                                  axis=1)*path_preemphasis[o]*scale
    return result


def init_workers(data):
    global STAGE
    STAGE = data


def dispersive_input(spec, s, signals, plan):
    """Propagate complete input words through taps and calibrated dispersive delays."""
    from input_validation import propagate_network
    fs=signals.shape[-1]//3
    t=(np.arange(3*fs)/fs-1.5)*T
    omega2=(2*np.pi*(np.fft.fftfreq(3*fs,T/fs)-(F-1)/(2*T)))**2
    teeth_omega2=(2*np.pi*(np.arange(F)-(F-1)/2)/T)**2
    ds=spec['input_dispersion']
    settings=dict(m=spec['m'],slot_ps=s.slot_ps,guide_mm=s.length,
                  half_fanout=spec.get('mirror',False),**spec['input'])
    grouped=plan['rf_group']
    waves=np.empty((plan['slots'],)+signals.shape,complex)
    phases=np.empty((plan['slots'],F),complex)
    for j in range(grouped):
        path=propagate_network(settings,t,signals[:,j::grouped,:],omega2,
                               ds.get('chip_beta2',-13.),ds.get('fiber_beta2',-21.7),which=j)
        for n,(wave,amplitude,beta_length) in enumerate(path):
            waves[n,:,j::grouped]=wave/amplitude
            phases[n]=np.exp(.5j*1e-6*beta_length*teeth_omega2*ds.get('compensation_fraction',1.))
    return waves,phases


def solve_section(job):
    r,o,source_branch,anchors = job
    d = STAGE
    c = replace(d['config'],output_rail=r,
                input_excess_db=d['input_loss'][r,o]+d['branch_db'][source_branch],
                output_excess_db=d['output_loss'][r])
    window=d['window']
    if d['word_echo'] is not None:
        echo=d['word_echo']
        if echo['count']==2:
            half=echo['burst']//2
            parity=source_branch+(d['chronological'][r,o]%echo['burst'])//half
            window=replace(window,word_echo_sign=(-1)**int(parity),
                           word_echo_transmission=echo['field'],pump_compensation=1.)
            c=replace(c,input_excess_db=c.input_excess_db+10*np.log10(2.)+echo['coupler_db'])
        else:
            p=source_branch//echo['initial_branches']
            if echo.get('compact'):
                half=echo['burst']//2
                p=source_branch+(d['chronological'][r,o]%echo['burst'])//half
            window=replace(window,word_copies=3,word_phase_turns=p/3,
                           word_echo_transmission=echo['field'],pump_compensation=1.)
    if d['dispersive_inputs'] is None:
        input_wave = d['signals'] * d['input_transfer'][r,o][None,:,:]
    else:
        input_wave = d['dispersive_inputs'][d['chronological'][r,o]]
    offsets=np.arange(d['natural_fold'])-o if d['natural_fold'] else None
    source=np.asarray(anchors)+(o-d['anchor_offset'] if d['natural_fold'] else 0)
    met, packet = archive.simulate_finite(c,window,native_input_waves=input_wave,
        weights=d['pre'][r],encoded_weights=d['masks'][r,o],
        group_ids=source,return_record=True,qpm_group=d['natural_fold'] or 1,record_offsets=offsets,
        record_words=d['record_words'])
    return r,o,len(anchors),packet,dict(pump=met['supplied_weight_fj_mac'],
        cold=met['cold_weight_fj_mac'],hot=met['hot_weight_fj_mac'],
        peak=met['pump_peak_W'],depletion=met['fractional_loaded_pump_loss_vs_free'])


def stage(s, spec, fold, inputs, logical, stress, seed, layer, workers, ip, op, schedule, preparation):
    sparse_mirror = spec.get('mirror',False)
    start = time.monotonic()
    cand = amplifier_candidate(s)
    pre_deskew=spec.get('pre_deskew_output') is not None
    if pre_deskew:
        from system_placement import PreDeskew
        out=PreDeskew(s,cand,seed+layer*49157+38,schedule,spec['pre_deskew_output'])
    else:
        out = archive.output_amplifier(s,cand,seed+layer*49157+38)
    shared_front=(spec.get('active_input') or {}).get('shared_front',False)
    front = None if shared_front else archive.front_amplifier(s,cand,seed+layer*49157+982)
    route = budget(RAILS,s.slot_ps*fold,s.gate_length,s.layout)
    gate, base_rf, _ = gate_and_demux(s,out,route)
    w = archive.weight(seed,layer,stress)
    truth = logical @ w.T
    reference = out.spectrum_to_wave(archive.native_spectra(truth))
    if inputs is None:
        inputs = out.spectrum_to_wave(archive.native_spectra(logical))
        inputs += out.vacuum(inputs.shape)
    local_truth = out.spectrum_to_wave(archive.native_spectra(
        archive.logical_coordinates(out.wave_to_spectrum(inputs)).conj()@w.T))
    signals = np.concatenate([front.apply(a[None])[0] for a in inputs]) if front else inputs
    config = archive.Config(length_mm=s.length,rows=1,depth=8,gain_db=s.front+s.gain-s.mask_db,
        material=s.material,brightness=s.brightness,mid_loss_db=s.mid_loss,
        return_db=s.source_return,return_field=s.matrix_coupler,reads=s.read_count,
        samples=out.fs,nodes=s.nodes,groups=F,calls=len(inputs),seed=seed+layer)
    record_words=spec.get('record_words',3)
    window = archive.Window(periods=5 if record_words==3 else record_words+2,
        per_word=out.fs,average_words=s.hold,release_start_words=s.release_start,
        calibration_iterations=s.calibration,pump_extension_words=s.pump_extend,
        pump_tail_words=s.pump_tail_words,persistent_refill=s.persistent_matrix,
        return_filter_halfwidth_teeth=s.return_filter_teeth,residual_qpm_rad_per_mm=s.qpm_drift_rad_mm,
        registration=s.registration,mux_taps=s.mux_taps)
    trim = 1/out.cell.out_filter[np.arange(F)*3] if s.terminal_equalize else np.ones(F,complex)
    pre = w.reshape(RAILS,D,N)
    if spec.get('output_prefilter'):
        with np.load(HERE/spec['output_prefilter'],allow_pickle=False) as calibrated:
            pre=calibrated['correction']@pre
    if s.gate_equalize:
        pre=archive.correction(s,out,gate)@pre
    if s.response_fit:
        left,right=archive.fit_native_transfers(s,cand)
        pre=left@pre
        pre=(pre.reshape(RAILS,D,RAILS,D).transpose(0,2,1,3)@right).transpose(0,2,1,3).reshape(RAILS,D,N)
    output_loss = np.array([s.output_excess+s.normalization_db+port['demux_db']+
        (0. if pre_deskew else schedule['destination_loss_db'][r]) for r,port in enumerate(route['per_output_rail'])])
    route_op=op
    if fold==1 and spec.get('output_dispersion') is not None:
        from output_optics import OutputSettings
        params={**spec['output'],'fold':1,'router':'natural','anchor_offset':0,'slot_ps':s.slot_ps}
        route_op=OutputSettings(**params)
    if getattr(route_op,'destination_mm',0.):
        from output_clock import destination_geometry
        output_loss+=destination_geometry(route_op,s.gate_length)['destination_added_active_guide_db_per_path']
    chronological = np.asarray(schedule['slot_index'])
    input_loss = np.asarray(ip['slot_input_excess_db'])[chronological]
    if fold == 1:
        scalar = np.ones(1)
    else:
        from output_optics import output_preemphasis
        scalar = output_preemphasis(op)
    anchor_offset = getattr(op,'anchor_offset',0)
    anchors, keep = carrier_map(fold,anchor_offset,sparse_mirror,spec.get('mirror_band','lower'))
    natural = getattr(op,'router',None)=='natural'
    programmed = masks(fold,anchor_offset,pre,out.rail_trim[:,None]*trim[None,:],
                       scalar,spec.get('preemphasis_scale',1.)*(2 if sparse_mirror else 1),keep)
    if pre_deskew:
        for (r,o),compiled in programmed.items():
            programmed[r,o]=compiled*10**(out.matrix_loss[r]/20)
    if natural:
        for (r,o), compiled in programmed.items():
            programmed[r,o]=np.roll(compiled,o-anchor_offset,axis=1)
    fabric=spec.get('output_dispersion')
    fabric_op=route_op
    if fabric is not None:
        if pre_deskew:raise ValueError("Choose one placement of the outgoing optical delay relative to its PSA.")
        from output_fabric import output_premask
        if fold>1 and not natural:raise ValueError("The dispersive output fabric expects physical native-carrier groups.")
        ph=output_premask(fabric_op,schedule,fabric)
        for (r,o),compiled in programmed.items():
            programmed[r,o]=compiled*ph[r,o][None,:,None]
    dispersed = None
    receipt=None
    if spec.get('active_input') is not None:
        from input_active_stream import active_wave_batch
        live=active_wave_batch(signals,ip,seed=seed+layer*49157+3471,brightness=s.brightness,
                               front_gain_db=s.front,**spec['active_input'])
        dispersed=live.pop('signals_by_slot')
        phases=live.pop('weight_preemphasis')
        full=live.pop('extra_weight_matrix_before_phase',None)
        input_loss=np.asarray(live['slot_input_excess_db'])[chronological]
        for (r,o),compiled in programmed.items():
            if full is not None:compiled=compiled@full[chronological[r,o]]
            programmed[r,o]=compiled*phases[chronological[r,o]][:,None,:]
        receipt=live
    elif spec.get('input_dispersion') is not None:
        dispersed,phases=dispersive_input(spec,s,signals,ip)
        if spec.get('input_basis_inverse'):
            from input_basis import full_weight_correction
            settings=dict(m=spec['m'],slot_ps=s.slot_ps,guide_mm=s.length,half_fanout=sparse_mirror,**spec['input'])
            for g in range(ip['rf_group']):
                operator=full_weight_correction(settings,out.fs,group=g,**spec['input_dispersion'])
                for (r,o),compiled in programmed.items():
                    compiled[g::ip['rf_group']]=compiled[g::ip['rf_group']]@operator[chronological[r,o]]
        else:
            for (r,o),compiled in programmed.items():
                # The data field enters the DFG as its complex conjugate.
                programmed[r,o]=compiled*phases[chronological[r,o]][None,None,:]
    from input_replay import wave_transfer
    transfer = wave_transfer(D//fold,fs=out.fs,slot_ps=s.slot_ps,guide_mm=s.length,
                             half_fanout=sparse_mirror,**spec['input'])
    if spec.get('column_deskew'):
        if dispersed is None:dispersed=signals[None]*transfer[:,None]
        losses=np.asarray(ip['column_input_excess_db'])
        attenuation=10**(-losses/20)
        from input_replay import CARDS
        lengths=10*losses/CARDS[ip['allocation']]['passive_db_cm']
        beta=(spec.get('input_dispersion') or {}).get('chip_beta2',-13.)
        om=2*np.pi*(np.fft.fftfreq(3*out.fs,T/out.fs)-(F-1)/(2*T))
        state=np.exp(.5j*1e-6*beta*lengths[:,None]*om**2)
        dispersed=np.fft.ifft(np.fft.fft(dispersed,axis=-1)*state,axis=-1)*attenuation[None,None,:,None]
        om_native=2*np.pi*(np.arange(F)-(F-1)/2)/T
        phase=np.exp(.5j*1e-6*beta*lengths[:,None]*om_native**2)
        for (r,o),compiled in programmed.items():
            programmed[r,o]=compiled*phase[:,None,:]/attenuation[:,None,None]
    echo=None
    branch_db=ip['group_relative_input_db']
    if spec.get('duplicate_word'):
        from input_replay import CARDS,C,NG
        if ip['burst']<2:raise ValueError("The two-output input butterfly needs at least two existing burst copies.")
        delay=T*C/NG
        loss=CARDS[ip['allocation']]
        count=3 if spec['duplicate_word'] in ('triple','triple_compact') else 2
        if s.slot_ps<=count*T:
            raise ValueError("Adjacent independently programmed weight packets overlap within the DFG guide.")
        echo=dict(count=count,burst=ip['burst'],coupler_db=loss['coupler_db'],
                  field=10**(-delay*loss['passive_db_cm']/10/20),delay_mm=delay,
                  added_two_port_couplers=RAILS,total_added_delay_mm=RAILS*delay,added_phase_trims=RAILS,
                  added_dense_mm2=RAILS*(delay*.01+.0012),
                  added_component_mm2=RAILS*(delay*.02+.60/7))
        if count==3:
            # Split each old spatial fanout into three, delay by 0,T,2T,
            # pass the 3x3 DFT, then feed disjoint row subsets on all ports.
            groups=ip['split_groups']
            echo.update(initial_branches=len(groups),added_two_port_couplers=3*RAILS*len(groups),
                        total_added_delay_mm=3*delay*RAILS*len(groups),added_phase_trims=3*RAILS*len(groups))
            echo['added_dense_mm2']=echo['added_two_port_couplers']*.0012+echo['total_added_delay_mm']*.01
            echo['added_component_mm2']=echo['added_two_port_couplers']*.60/7+echo['total_added_delay_mm']*.02
            branch_db=[]
            for p in range(3):
                for b,size in enumerate(groups):
                    n=len(range(p,size,3))
                    branch_db.append(ip['group_relative_input_db'][b]+3*loss['coupler_db']+
                                     20*np.log10(3*np.sqrt(n/size)))
            if spec['duplicate_word']=='triple_compact':
                buses=sum(groups)
                uneven=len(groups)*sum((s/buses)**2 for s in groups)
                branch_db=[5*loss['coupler_db']+20*np.log10(3*np.sqrt(len(range(p,buses,3))/buses))
                           -10*np.log10(uneven) for p in range(3)]
                echo.update(compact=True,added_two_port_couplers=4*RAILS,total_added_delay_mm=3*delay*RAILS,
                            added_phase_trims=4*RAILS)
                echo['added_dense_mm2']=4*RAILS*.0012+3*delay*RAILS*.01
                echo['added_component_mm2']=4*RAILS*.60/7+3*delay*RAILS*.02
        echo['added_dense_mm2']+=echo['added_phase_trims']*.003
        echo['added_component_mm2']+=echo['added_phase_trims']*.06
    ctx = dict(config=config,window=window,signals=signals,pre=pre,masks=programmed,
               input_transfer=transfer[chronological],
               input_loss=input_loss,output_loss=output_loss,branch_db=branch_db,
               natural_fold=fold if natural else 0,anchor_offset=anchor_offset,
               dispersive_inputs=dispersed,chronological=chronological,record_words=record_words,word_echo=echo)
    proxies = np.zeros((3,),float)
    max_pump = 0.
    max_depletion = 0.
    branch_count=len(branch_db)
    banks=[anchors[b::branch_count] for b in range(branch_count)]
    jobs = [(r,o,b,chunk.tolist()) for r in range(RAILS) for o in range(fold)
            for b,bank in enumerate(banks)
            for chunk in np.array_split(bank,int(np.ceil(len(bank)/s.chunksize)))]
    parts_shape=(RAILS,fold,fold) if natural else (RAILS,fold)
    parts = np.zeros(parts_shape+(len(inputs),record_words*out.fs),dtype=complex)
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('fork'),
                             initializer=init_workers,initargs=(ctx,)) as pool:
        for r,o,count,packet,met in pool.map(solve_section,jobs):
            parts[r,o] += packet
            proxies += np.array([met['pump'],met['cold'],met['hot']])*count/(RAILS*F)
            max_pump = max(max_pump,met['peak'])
            max_depletion = max(max_depletion,abs(met['depletion']))
    # Each sparse packet here is centered on its own slot. Reassembly shifts a
    # full record, including edges/leakage, onto the correct native reference.
    clock_details=None
    if fabric is not None:
        from output_fabric import native_output_fabric
        captured=parts[:,:,None] if fold==1 else parts
        issue_ps=max(6700.,s.slot_ps*RAILS*fold,ip['issue_ns']*1000)
        native,clock_details=native_output_fabric(captured,fabric_op,out.fs,issue_ps,s.gate_length,schedule,fabric,
            applied_destination_loss_db=schedule['destination_loss_db'],shutter_width=s.gate_width,
            shutter_shift=s.gate_shift,floor_db=s.gate_floor_db)
        raw=native.transpose(1,0,2)
        base_rf+=clock_details['periodic_demux_rf_change_fj_per_mac']
    elif record_words>3:
        if not natural:raise ValueError("The extended output clock currently requires a natural-carrier bank.")
        from output_clock import natural_output_ports
        # Propagate physical neighboring packets, route leakage and shutter.
        # The native PSA always receives a full three-word clock with both guards.
        issue_ps=max(6700.,s.slot_ps*RAILS*fold,ip['issue_ns']*1000)
        native,clock_details=natural_output_ports(parts,op,out.fs,issue_ps,s.gate_length,
            destination_loss_db=np.zeros(RAILS) if pre_deskew else schedule['destination_loss_db'],
            shutter_width=s.gate_width,shutter_shift=s.gate_shift,floor_db=s.gate_floor_db)
        raw=native.transpose(1,0,2)
        base_rf+=clock_details['periodic_demux_rf_change_fj_per_mac']
    elif fold == 1:
        raw = parts[:,0].transpose(1,0,2)*gate
    else:
        from output_optics import reassemble_destinations
        raw = reassemble_destinations(parts,op).transpose(1,0,2)*gate
    raw += out.vacuum(raw.shape,s.noise_factor)
    sampled = [out.apply(a[None]) for a in raw]
    emitted = np.concatenate([x[0] for x in sampled])
    clean = np.concatenate([x[1] for x in sampled])
    rss = np.sum(abs(emitted-reference)**2,axis=(1,2))
    expected = np.sum(abs(reference)**2,axis=(1,2))
    gains = 20*np.log10(np.maximum(1e-30,abs(np.sum(local_truth.conj()*clean,axis=(1,2)))/
                                                       np.sum(abs(local_truth)**2,axis=(1,2))))
    aout = out.meter()
    ain = front.meter() if front else None
    from amplifier import HPJ
    peak=lambda fields:float(np.max(np.abs(fields)**2)*HPJ*s.brightness/T)
    ledger = dict(matrix_fj=float(proxies[0]), input_amp_fj=ain['supplied_fj_mac'] if ain else 0.,
                  output_amp_fj=aout['supplied_fj_mac'], native_gate_rf_fj=base_rf,
                  input_replay_rf_fj=receipt['rf_fj_mac'] if receipt else preparation['input_rf_fj'],
                  input_replay_pump_fj=receipt['pump_fj_mac'] if receipt else 0.,
                  output_reassembly_rf_fj=preparation['output_rf_fj'])
    ledger['total_fj'] = sum(ledger.values())
    return truth,emitted,dict(stage=layer+1,**ledger,cold_matrix_fj=float(proxies[1]),
        hot_matrix_fj=float(proxies[2]),field_rms=float(np.sqrt(rss.sum()/expected.sum())),
        logical_rms=float(np.linalg.norm(archive.logical_coordinates(out.wave_to_spectrum(emitted)).real-truth)/np.linalg.norm(truth)),
        per_input_field_rms=np.sqrt(rss/expected).tolist(),local_gain_db=gains.tolist(),
        target_peak_w=peak(reference),input_peak_w=peak(inputs),entrance_to_restorer_peak_w=peak(raw),
        emitted_peak_w=peak(emitted),coherent_and_upstream_rms=float(np.linalg.norm(clean-reference)/np.linalg.norm(reference)),
        guard_spill_relative_energy=float((np.sum(abs(emitted[...,:out.fs])**2)+
            np.sum(abs(emitted[...,2*out.fs:])**2))/expected.sum()),
        output_restorer_placement=aout if pre_deskew else 'after output alignment',
        output_clock=clock_details,active_input=receipt,duplicated_word=echo,
        matrix_peak_w=max_pump,amp_peak_w=max(aout['actual_peak_w_per_guide'],ain['actual_peak_w_per_guide'] if ain else 0.),
        max_chunk_mean_depletion=max_depletion, visits_per_vector=sum(len(j[3]) for j in jobs)*8,
        rail_calls=len(inputs)*RAILS,programmed_native_carriers=np.flatnonzero(keep).tolist(),
        physical_anchor_carriers=anchors.tolist(),search_elapsed_s=time.monotonic()-start)


def evaluate(spec, workers=8, out_path=None):
    from input_replay import evaluate as input_plan
    from schedule import plan as schedule_plan
    since = time.monotonic()
    m = int(spec['m'])
    if m not in (32,64,128): raise ValueError('Invalid effective rows per step.')
    fold = D//m
    s = archive.System(**{**FROZEN,**spec.get('system',{})})
    if s.depth!=8 or s.rows!=1 or s.fold!=8: raise ValueError('Expected 8-section fixed-carrier bus')
    from fractions import Fraction
    from mux import topology
    aperture = Fraction(str(s.hold))
    s=replace(s,normalization_db=topology(256,aperture.denominator,aperture.numerator)['headroom_db'])
    sparse_mirror = spec.get('mirror',False)
    ip = input_plan(m, slot_ps=s.slot_ps, guide_mm=s.length,half_fanout=sparse_mirror, **spec['input'])
    schedule = schedule_plan(fold,s.slot_ps,**spec.get('schedule',{}))
    if fold == 1:
        op = None
        out_info = dict(rf_fj_mac=0.,mode='native fixed collector')
    else:
        from output_optics import OutputSettings, output_cost
        op = OutputSettings(**dict(spec['output'],fold=fold,slot_ps=s.slot_ps,
                                   offset_stride=schedule['offset_stride']))
        out_info = output_cost(op)
    files = [HERE/'system_replay.py',HERE/'system_placement.py',HERE/'input_replay.py',HERE/'input_validation.py',HERE/'output_optics.py',
             HERE/'schedule.py',BASE/'section/finite.py',BASE/'section/bus.py',BASE/'section/calibrate.py']
    if spec.get('active_input') is not None:files.extend([HERE/'input_active_stream.py',HERE/'input_active.py'])
    if spec.get('record_words',3)>3:files.append(HERE/'output_clock.py')
    if spec.get('output_dispersion') is not None:files.extend([HERE/'output_fabric.py',HERE/'output_clock.py'])
    if spec.get('input_basis_inverse'):files.append(HERE/'input_basis.py')
    if spec.get('output_prefilter'):files.append(HERE/spec['output_prefilter'])
    source_sha256 = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    prep = dict(input_rf_fj=ip['rf_fj_mac'],output_rf_fj=out_info['rf_fj_mac'])
    logical,stress = draw_case(spec['seed'],spec['calls'],spec.get('challenge','dense'))
    stages = []
    fields = None
    for layer in range(2):
        logical,fields,row = stage(s,spec,fold,fields,logical,stress,spec['seed'],layer,
                                   workers,ip,op,schedule,prep)
        stages.append(row)
        if out_path:
            write_json(out_path.with_suffix('.progress.json'),{'spec':spec,'stages':stages})
    totals = [z['total_fj'] for z in stages]
    # Slot feasibility is reported separately from the optical pipeline latency.
    active=stages[0]['active_input'] or {}
    minimum_issue = (s.slot_ps*RAILS*fold+active.get('initial_input_latency_ps',0.))/1000
    actual_issue = max(6.7,minimum_issue,ip['issue_ns'])
    buses = int(np.ceil((F//2 if sparse_mirror else F)/fold))
    return dict(spec=spec,status='ok',source_sha256=source_sha256,
        archive_settings=asdict(s),input_plan=ip,output_plan=out_info,output_schedule=schedule,
        additional_data_fiber_ports=ip['additional_data_fiber_ports']+schedule['data_fiber_ports'],
        stages=stages,mean_total_fj=float(np.mean(totals)),
        one_stage_rms=stages[0]['field_rms'],two_stage_rms=stages[1]['field_rms'],
        logical_rms=[r['logical_rms'] for r in stages],
        worst_local_gain_db=min(min(r['local_gain_db']) for r in stages),
        minimum_slot_train_ns=minimum_issue,matched_issue_ns=actual_issue,
        slot_only_tops=2*N*N/1000/minimum_issue,matched_tops=2*N*N/1000/actual_issue,
        matrix_guides=buses*8,active_replay_guides=active.get('guides_added',0),
        nonlinear_guides=buses*8+2*RAILS+active.get('guides_added',0)-active.get('front_guides_replaced',0),
        pump_interfaces=2*buses*8+32+active.get('ports_added',0)-active.get('front_pump_landings_replaced',0),
        code_mask_packets=F*64//(2 if sparse_mirror else 1),elapsed_s=time.monotonic()-since)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('config',type=Path)
    ap.add_argument('output',type=Path)
    ap.add_argument('--workers',type=int,default=8)
    args=ap.parse_args()
    spec=json.loads(args.config.read_text())
    from contextlib import nullcontext
    from system_queue import worker_slots,timed_parent_deadline
    controlled=args.output.resolve().parent==(HERE/'replay/results')
    deadline=timed_parent_deadline() if controlled else None
    with worker_slots(args.workers,args.config.stem) if controlled else nullcontext():
        if controlled and args.output.exists():sys.exit(0)
        if deadline is not None and time.time()>=deadline:
            sys.exit("The timed study ended before this trial acquired its CPU reservation.")
        res=evaluate(spec,args.workers,args.output)
    write_json(args.output,res)
    args.output.with_suffix('.progress.json').unlink(missing_ok=True)
    print(args.output, res['mean_total_fj'], res['one_stage_rms'],res['two_stage_rms'],res['worst_local_gain_db'],flush=True)
