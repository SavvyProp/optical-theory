"""Join loaded dot sections, physical packet collection, and native pump amplifiers."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import argparse
import json
import math
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'section'),str(HERE/'restoration'),str(HERE/'layout'),str(HERE.parent/'eight-rail-energy-3h')]
from finite import Config, Window, simulate_finite
from cascade import Candidate, pump_settings, weight, draw_inputs
from amplifier import CascadedPSA, NativePSA, native_spectra, logical_coordinates, PORT, RAILS, F, D, N
sys.path.append(str(HERE.parent/"2026-11-29-mvm-design-search/results/spatial-awgr-4h/modes"))
from rf_schedule import _device_pulse

T=1000/24


@dataclass(frozen=True)
class System:
    name: str='unfolded'
    gain: float=41.
    front: float=8.
    source_return: float=1.7
    amp_return: float|None=None
    brightness: float=500000.
    input_amp_length: float=.82
    output_amp_length: float=4.
    input_coupling: float=.56629
    output_coupling: float=.6
    input_extra_db: float=0.
    output_extra_db: float=.3
    mask_db: float=.35
    input_feed: float=1.
    output_feed: float=1.26
    amp_eta: float=20.44
    terminal_pad: float=16.
    gate: str='rf'
    gate_length: float=4.5
    gate_width: float=T
    gate_shift: float=0.
    gate_floor_db: float=40.
    amp_guard: float=2.
    # Applied to the *mask*, the two port losses are also propagated below.
    input_excess: float=1.36
    output_excess: float=2.55
    mid_loss: float=.35
    length: float=9.
    rows: int=1
    depth: int=8
    material: str='reference_low_loss_fig2_gvd'
    hold: float=2.25
    release_start: float=1.10
    normalization_db: float=.15794
    pump_extend: float=0.
    read_count: int=96
    matrix_coupler: float=.75
    # This is the vacuum variance at the entrance to the final PSA relative to
    # a vacuum field. The section stream supplies a separate spontaneous probe.
    noise_factor: float=1.25
    nodes: int=20
    calibration: int=1
    gate_equalize: bool=False
    gate_regularizer: float=.1
    terminal_equalize: bool=True
    phase_rms: float=0.
    chunksize: int=11
    hadamard: bool=False
    hadamard_loss: float=0.
    mux_taps: int=0
    registration: str='full'
    gate_exact: bool=False
    complex_gate: bool=False
    route_exact: bool=False
    fold: int=1
    slot_ps: float=180.
    layout: str='component'
    output_amp_group: int=1
    amp_group_ratio: float=1.10
    input_cold: float=1.
    output_cold: float=1.
    persistent_matrix: bool=False
    return_filter_teeth: float|None=None
    qpm_drift_rad_mm: float=0.
    pump_tail_words: float=0.
    response_fit: bool=False
    fit_vectors: int=128
    fit_penalty: float=.04
    front_first_fraction: float=1.
    front_second_length_ratio: float=1.
    front_second_feed_scale: float=1.
    spread_output: bool=False
    output_stages: int=1
    pair_first_db: float=20.
    pair_first_mm: float=5.
    pair_last_mm: float=2.4
    pair_first_coupler: float=.68
    pair_last_coupler: float=.57
    pair_link_db: float=.15
    pair_first_feed: float=1.
    pair_last_feed: float=1.
    pair_first_cold: float=1.
    pair_last_cold: float=1.


def hadamard():
    from scipy.linalg import hadamard as scipy_hadamard
    return scipy_hadamard(RAILS)/np.sqrt(RAILS)


def gating(s, fs):
    t=(np.arange(3*fs)/fs-1)*T
    if s.gate=='optical':
        return np.ones_like(t),0.,dict(mode='pump window alone')
    pulse=_device_pulse(s.gate_length,2,2,s.gate_width)
    edge=pulse['equivalent_full_ramp_ps']
    x=np.clip(.5+(s.gate_width/2-abs(t-T/2-s.gate_shift))/edge,0.,1.)
    floor=10**(-s.gate_floor_db/10)
    amplitude=np.sqrt(floor+(1-floor)*np.sin(np.pi*x/2)**2)
    if s.gate_exact:
        from gates import field_trace
        measured, rail_fields, pulse=field_trace(s.gate_length,s.gate_width)
        # Chronological paired electrodes have slightly different transfer.
        tt=t-T/2-s.gate_shift
        per_pair=np.array([np.interp(tt,measured,row,left=0,right=0) for row in rail_fields])
        if s.complex_gate:
            # Static arm imbalance leaves a quadrature leakage field at the
            # null. Crossing the null reverses the signed interferometer field.
            per_pair=per_pair+1j*np.sqrt(floor*np.maximum(0.,1-per_pair**2))
        else:
            per_pair=np.sqrt(floor+(1-floor)*per_pair**2)
        amplitude=np.tile(per_pair,(RAILS//2,1))[None,:,:]
    return amplitude,4*pulse['wall_pj']*1000/N**2,dict(mode='shared eight output-rail MZIs',edge_ps=edge,**pulse)


def correction(s, amp, shutter):
    """Static preconditioning on the signed real port for the gate's aperture."""
    if not s.gate_equalize:
        return np.eye(D)
    fs=amp.fs
    t=np.arange(3*fs)/fs-1
    tones=np.exp(2j*np.pi*t[:,None]*np.arange(F))
    native=tones@PORT
    target=native*((t>=0)&(t<1))[:,None]
    # In the central word every carrier is fully formed. Outside it only
    # the near-edge continuation gets strong PSA gain.
    g=amp.cell.win
    gain=np.cosh(g*amp.cell.r)+np.sinh(g*amp.cell.r)
    flat=np.exp(amp.cell.r)
    box=(np.abs(t-.5)<.69)
    mean_shutter=shutter.reshape(-1,len(t)).mean(axis=0)
    transfer=native*(mean_shutter*gain/flat*box)[:,None]
    gram=(transfer.conj().T@transfer).real
    rhs=(transfer.conj().T@target).real
    return np.linalg.solve(gram+s.gate_regularizer*fs*np.eye(D),rhs+s.gate_regularizer*fs*np.eye(D))


def front_amplifier(s,p,seed):
    if not s.front:
        return None
    r=s.front_first_fraction
    if r==1.:
        return NativePSA(replace(pump_settings(p,input_side=True),cold_amplitude_scale=s.input_cold),seed)
    first=replace(p,input_gain_db=r*p.input_gain_db,input_extra_db=r*p.input_extra_db)
    second=replace(p,input_gain_db=(1-r)*p.input_gain_db,input_extra_db=(1-r)*p.input_extra_db,
        input_length_mm=p.input_length_mm*s.front_second_length_ratio,
        input_feed_scale=p.input_feed_scale*10**(first.input_gain_db/10)*s.front_second_feed_scale)
    return CascadedPSA(replace(pump_settings(first,input_side=True),cold_amplitude_scale=s.input_cold),
                       replace(pump_settings(second,input_side=True),cold_amplitude_scale=s.input_cold),seed)


def output_amplifier(s,p,seed):
    if s.output_stages==2:
        from twostep import output_pair
        return output_pair(s,p,seed)
    return NativePSA(replace(pump_settings(p),group=s.output_amp_group,
        length_ratio=s.amp_group_ratio,cold_amplitude_scale=s.output_cold),seed)


def fit_native_transfers(s,p):
    """Calibrate two fixed real-linear inverse maps, using independent normalized inputs."""
    rng=np.random.default_rng(371904)
    probe_out=output_amplifier(replace(s,output_cold=1.),p,412530)
    probe_in=front_amplifier(replace(s,input_cold=1.),p,89492)
    gate=gating(s,probe_out.fs)[0]
    trim=1/probe_out.cell.out_filter[np.arange(F)*3] if s.terminal_equalize else np.ones(F,complex)
    data=[]; front=[]; back=[]
    for index in range(s.fit_vectors+8):
        x=rng.normal(size=N)
        wave=probe_out.spectrum_to_wave(native_spectra(x))
        if probe_in:
            _,got=probe_in.apply(wave)
            front_sample=logical_coordinates(probe_out.wave_to_spectrum(got)).real.reshape(RAILS,D)/10**(s.front/20)
        else:
            front_sample=x.reshape(RAILS,D)
        periodic=probe_out.spectrum_to_wave(native_spectra(x)*trim*probe_out.rail_trim[:,None])
        periodic=np.tile(periodic[...,probe_out.cell.sl],(1,1,3))
        _,restored=probe_out.apply(periodic*gate*10**(-s.gain/20))
        if index>=8:
            data.append(x.reshape(RAILS,D)); front.append(front_sample)
            back.append(logical_coordinates(probe_out.wave_to_spectrum(restored)).real.reshape(RAILS,D))
    x=np.concatenate(data)
    def inverse(y):
        y=np.concatenate(y)
        # Correct repeatable mean linear transfer at this brightness. A small
        # ridge retains the identity in directions poorly measured by the probes.
        amount=s.fit_penalty*len(x)
        return np.linalg.solve(y.T@y+amount*np.eye(D), y.T@x+amount*np.eye(D)).T
    return inverse(back),inverse(front)


def work(job):
    c,f,x,w,trim,indices=job
    result,record=simulate_finite(c,f,native_input_waves=x,weights=w,
            output_preemphasis=trim,group_ids=indices,return_record=True)
    return c.output_rail,len(indices),result,record


def evaluate(s, seed, calls, challenge, workers, progress=None, checkpoint=None):
    since=time.monotonic()
    p=Candidate(loss_db=s.gain, input_gain_db=s.front,
        output_nominal_extra_db=s.output_extra_db,input_extra_db=s.input_extra_db,
        input_length_mm=s.input_amp_length,output_length_mm=s.output_amp_length,
        input_coupler=s.input_coupling,output_coupler=s.output_coupling,
        return_db=s.source_return if s.amp_return is None else s.amp_return,brightness=s.brightness,
        output_feed_loading=s.output_feed,input_feed_scale=s.input_feed,guard_ps=s.amp_guard,
        eta=s.amp_eta,terminal_pad=s.terminal_pad,preemphasis=s.terminal_equalize)
    logical,stress=draw_inputs(seed,calls,challenge)
    physical=None
    stages=[]
    identity=json.dumps([asdict(s),seed,calls,challenge],sort_keys=True)
    if checkpoint is not None and checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as saved:
            if str(saved['identity'])!=identity:
                raise ValueError('Saved optical field belongs to a different circuit or input set.')
            physical=saved['physical'];logical=saved['logical'];stages=json.loads(str(saved['stages']))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for layer in range(len(stages),2):
            start=time.monotonic()
            out=output_amplifier(s,p,seed+layer*49157+38)
            front=front_amplifier(s,p,seed+layer*49157+982)
            gate,rf,gate_detail=gating(s,out.fs)
            route=None
            if s.fold>1:
                from folding import budget
                route=budget(s.fold,s.slot_ps,s.gate_length,s.layout)
                rf+=route['output_demux_fj_mac']
                if s.route_exact:
                    from gates import field_trace
                    times,fields,_=field_trace(s.gate_length,T+12.,group=1)
                    clock=(np.arange(3*out.fs)/out.fs-1.5)*T
                    cross=np.interp(clock,times,fields[0],left=0.,right=0.)
                    cross=cross+1j*np.sqrt(10**(-s.gate_floor_db/10)*np.maximum(0.,1-cross**2))
                    route_transfer=np.array([cross**(r%s.fold).bit_count() for r in range(RAILS)])
                    gate=gate*route_transfer[None,:,:]
            w=weight(seed,layer,stress)
            truth=logical@w.T
            realref=out.spectrum_to_wave(native_spectra(truth))
            if physical is None:
                physical=out.spectrum_to_wave(native_spectra(logical))
                physical+=out.vacuum(physical.shape)
            local_truth=out.spectrum_to_wave(native_spectra(logical_coordinates(out.wave_to_spectrum(physical)).conj()@w.T))
            signals=physical
            if front:
                signals=np.concatenate([front.apply(a[None])[0] for a in signals],axis=0)
            prog=correction(s,out,gate)
            pre=w.reshape(RAILS,D,N)
            if s.hadamard:
                pre=np.einsum('ab,bjk->ajk',hadamard(),pre)
            pre=prog@pre
            if s.response_fit:
                left,right=fit_native_transfers(s,p)
                pre=left@pre
                pre=(pre.reshape(RAILS,D,RAILS,D).transpose(0,2,1,3)@right).transpose(0,2,1,3).reshape(RAILS,D,N)
            spread=None
            if s.spread_output:
                from crest.spacetime import SpaceTime
                spread=SpaceTime(out)
                pre=spread.program(pre)

            rc=Config(length_mm=s.length,rows=s.rows,depth=s.depth,gain_db=s.front+s.gain-s.mask_db,
                material=s.material,brightness=s.brightness,mid_loss_db=s.mid_loss,input_excess_db=s.input_excess,
                output_excess_db=s.output_excess+s.normalization_db,
                calibration_scale=10**(s.hadamard_loss/20) if s.hadamard else 1.,
                return_db=s.source_return,return_field=s.matrix_coupler,reads=s.read_count,
                samples=out.fs,nodes=s.nodes,groups=F//s.rows,calls=calls,seed=seed+layer,
                jitter_rad=s.phase_rms)
            fw=Window(per_word=out.fs,average_words=s.hold,release_start_words=s.release_start,
                calibration_iterations=s.calibration,pump_extension_words=s.pump_extend,
                pump_tail_words=s.pump_tail_words,persistent_refill=s.persistent_matrix,
                return_filter_halfwidth_teeth=s.return_filter_teeth,residual_qpm_rad_per_mm=s.qpm_drift_rad_mm)
            trim=1/out.cell.out_filter[np.arange(F)*3] if s.terminal_equalize else np.ones(F,complex)
            group_count=F//s.rows
            chunks=[list(range(i,min(group_count,i+s.chunksize))) for i in range(0,group_count,s.chunksize)]
            if 'registration' in Window.__dataclass_fields__:
                fw=replace(fw,registration=s.registration)
            if s.mux_taps:
                if 'mux_taps' not in Window.__dataclass_fields__:
                    raise ValueError('The requested discrete FIR is unavailable.')
                fw=replace(fw,mux_taps=s.mux_taps)
            def jobs():
                for a in range(RAILS):
                    rail=replace(rc,output_rail=a)
                    if route:
                        extra=route['per_output_rail'][a]
                        rail=replace(rail,input_excess_db=rail.input_excess_db+extra['input_delay_db'],
                            output_excess_db=rail.output_excess_db+extra['demux_db']+extra['output_delay_db'])
                    for ids in chunks:
                        yield rail,fw,signals,pre[a],trim*out.rail_trim[a],ids
            raw=np.zeros_like(realref)
            pump=0.;cold_pump=0.;hot_pump=0.;pump_peak=0.;max_deplete=0.; max_chunk_error=0.
            for a,n,met,packet in pool.map(work,jobs(),chunksize=1):
                raw[:,a]+=packet
                pump+=met['supplied_weight_fj_mac']*n/(RAILS*group_count)
                cold_pump+=met['cold_weight_fj_mac']*n/(RAILS*group_count)
                hot_pump+=met['hot_weight_fj_mac']*n/(RAILS*group_count)
                pump_peak=max(pump_peak,met['pump_peak_W'])
                max_deplete=max(max_deplete,abs(met['fractional_loaded_pump_loss_vs_free']))
                max_chunk_error=max(max_chunk_error,met.get('adjoint_max_final_relative',0))
            # Vacuum at the final active port, plus excess from phase conjugating
            # bright pumps. Dense controls vary the relative variance explicitly.
            raw*=gate
            raw+=out.vacuum(raw.shape,s.noise_factor)
            results=[out.apply(v[None]) for v in raw]
            physical=np.concatenate([r[0] for r in results],axis=0)
            clean=np.concatenate([r[1] for r in results],axis=0)
            if spread is not None:
                physical=spread.decode(physical,vacuum=True)
                clean=spread.decode(clean,vacuum=False)
            if s.hadamard:
                transmission=10**(-s.hadamard_loss/20)
                physical=transmission*np.einsum('ab,cbk->cak',hadamard(),physical)
                physical+=np.sqrt(1-transmission**2)*out.vacuum(physical.shape)
                clean=transmission*np.einsum('ab,cbk->cak',hadamard(),clean)
            rss=np.sum(abs(physical-realref)**2,axis=(1,2))
            target=np.sum(abs(realref)**2,axis=(1,2))
            aligned=np.sum(local_truth.conj()*clean,axis=(1,2))
            local_gain=20*np.log10(np.maximum(1e-30,abs(aligned)/np.sum(abs(local_truth)**2,axis=(1,2))))
            aout=out.meter();ain=front.meter() if front else None
            front_fj=ain['supplied_fj_mac'] if ain else 0.
            outputs=dict(stage=layer+1, matrix_fj=pump, input_amp_fj=front_fj, output_amp_fj=aout['supplied_fj_mac'],gate_fj=rf,
                cold_matrix_fj=cold_pump,hot_matrix_fj=hot_pump,
                total_fj=pump+front_fj+aout['supplied_fj_mac']+rf, field_rms=float(np.sqrt(rss.sum()/target.sum())),
                each_field_rms=np.sqrt(rss/target).tolist(), local_gain_db=local_gain.tolist(),
                logical_rms=float(np.linalg.norm(logical_coordinates(out.wave_to_spectrum(physical)).real-truth)/np.linalg.norm(truth)),
                output_energy_outside_word=float((abs(physical[:,:,:out.fs])**2).sum()+(abs(physical[:,:,2*out.fs:])**2).sum())/float(target.sum()),
                matrix_peak_w=pump_peak, amp_peak_w=max(aout['actual_peak_w_per_guide'],ain['actual_peak_w_per_guide'] if ain else 0.),
                largest_abs_chunk_mean_pump_depletion=max_deplete, amplifier_meters=[ain,aout], gate=gate_detail,
                seconds=time.monotonic()-start)
            stages.append(outputs);logical=truth
            if checkpoint is not None and layer==0:
                tmp=checkpoint.with_suffix('.tmp.npz')
                np.savez(tmp,identity=identity,physical=physical,logical=logical,stages=json.dumps(stages))
                tmp.replace(checkpoint)
            if progress:
                progress(dict(settings=asdict(s),seed=seed,calls=calls,challenge=challenge,stages=stages))
    return dict(status='ok', settings=asdict(s),seed=seed,calls=calls,challenge=challenge,stages=stages,
        mean_total_fj=float(np.mean([z['total_fj'] for z in stages])),worst_local_gain_db=min(min(z['local_gain_db']) for z in stages),
        one_stage_rms=stages[0]['field_rms'],two_stage_rms=stages[-1]['field_rms'],elapsed_s=time.monotonic()-since)


def save(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=1,allow_nan=False)+'\n');tmp.replace(path)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--workers',type=int,default=6)
    args=parser.parse_args();c=json.loads(args.config.read_text());s=System(**c['system'])
    args.out.parent.mkdir(exist_ok=True,parents=True)
    result=evaluate(s,c['seed'],c['calls'],c.get('challenge','dense'),args.workers,
                    progress=lambda r:save(args.out.with_suffix('.progress.json'),r))
    save(args.out,result)
    print(args.out, result['mean_total_fj'],result['one_stage_rms'],result['two_stage_rms'],result['worst_local_gain_db'],flush=True)
