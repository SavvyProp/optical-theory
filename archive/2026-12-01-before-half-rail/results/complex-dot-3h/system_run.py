"""Two independent dense complex matrices joined by their finite optical ports."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,dataclass,replace
import json
import multiprocessing
from pathlib import Path
import sys,time
import numpy as np
from complex_mvm import Port,RowMultiplier,complex_normal
from finite_complex import Section,simulate_paths
from guide_search import HERE,T,save
from routing_complex import routing,output_clock,gate_samples,tap_waveforms
from sideband import Sideband,Gain,GainChain,PassiveOutput,pilots,loaded_pilots,regularized_inverse,unpumped_transfer
from pulse import synthesize,analyze
from transport import interleave,disperse


@dataclass(frozen=True)
class Design:
    size:int=512
    width:int=128
    pitch_ghz:float=24.
    phase_reference:str='flat'
    rows:int=64
    signal_reuse:int=1
    partial_depth:int=0
    matrix_length:float=9.
    front_db:float=9.
    output_db:float=39.
    front_length:float=1.
    front_groups:int=1
    out_length:float=4.
    output_split:float=0.
    output_sections:int=1
    share_output:bool=False
    out_first_length:float=4.
    conjugate_first:bool=False
    gap:int=16
    gain_guard:float=3.
    gain_coupling:float=.68
    matrix_coupling:float=.74
    gain_loading:float=1.
    feed_mode:str="legacy"
    brightness:float=500000.
    roll:float=0.
    reuse:int=96
    mask_trim_db:float=0.
    material:str='reference_low_loss_fig2_gvd'
    hold:float=2.
    release:float=1.08
    pad_ps:float=1.5
    slot_words:int=5
    min_issue_ns:float=0.
    input_replay:str='butterfly'
    burst:int=4
    read_tap:float=.65
    loop_gain_db:float=0.
    loop_gain_length:float=3.
    gate_mm:float=9.
    gate_width:float=44.
    gate_position:str="before"
    tap_width:float=58.
    input_beta2:float=-13.
    output_beta2:float=-13.
    pump_gdd:float=0.
    return_phase:float=0.
    end_cal:str="diagonal"
    pilot_blend:float=.5
    filter_type:str="butterworth"
    fir_taps:int=17
    order:int=5
    filter_extra:float=12.
    shot_excess:float=0.
    phase_rad:float=.008
    qpm_error:float=0.
    weight_bits:int=0
    weight_amplitude_rms:float=0.
    weight_phase_rms:float=0.
    paired_pumps:bool=False
    pair_insertion_db:float=1.
    pair_extinction_db:float=20.
    pair_dgd_ps:float=.025
    pair_phase_rms:float=.025
    return_db:float=1.7
    residual_gdd:bool=True
    filter_phase:float=0.
    filter_delay_fs:float=0.
    conjugate_output:bool=False
    mode_extinction_db:float=20.
    mode_loss_db:float=.5
    alternate_bands:bool=False

    def __post_init__(self):
        if self.alternate_bands and not self.conjugate_output:
            raise ValueError('Alternating bands require the conjugated-output row program.')
        if self.conjugate_output and (self.mode_loss_db<0 or self.mode_extinction_db<0 or
                                      not np.isfinite([self.mode_loss_db,self.mode_extinction_db]).all()):
            raise ValueError('Mode loss and extinction must be finite nonnegative dB values.')

    @property
    def output_guide_count(self):
        if self.conjugate_output and self.output_sections==0:
            if self.output_db or self.output_split:raise ValueError('A passive output has zero gain and no gain split.')
            return 0
        if self.output_sections not in (1,2,3,4):
            raise ValueError('Choose one to four output guides.')
        return max(self.output_sections,2 if self.output_split else 1)


@dataclass(frozen=True)
class Simulation:
    seed:int=198653
    calls:int=3
    stages:int=2
    nodes:int=10
    iterations:int=4
    workers:int=8
    chunksize:int=8
    fs_multiple:int=4
    periods:int=7
    words:int=5
    noise:bool=True
    challenge:str='dense'
    input_amplitude:float=1.
    input_pattern:str="dense"
    full_period:bool=False
    stage_mask_trim_db:tuple[float, ...]=()


def metrics(value,reference):
    norm=np.sum(abs(reference)**2,axis=(-1,-2))
    valid=norm>1e-24
    absolute=np.sqrt(np.mean(abs(value-reference)**2,axis=(-1,-2)))
    per_vector=[None]*len(norm)
    if not np.any(valid):
        return dict(rms=None,per_vector_rms=per_vector,min_gain_db=None,mean_gain_db=None,
                    max_phase_deg=None,fitted_rms=None,absolute_rms=absolute.tolist())
    v=value[valid];r=reference[valid]
    fit=np.sum(v*r.conj(),axis=(-1,-2))/norm[valid]
    errors=np.linalg.norm((v-r).reshape(len(v),-1),axis=1)/np.sqrt(norm[valid])
    for index,error in zip(np.flatnonzero(valid),errors):per_vector[index]=float(error)
    shape_err=np.linalg.norm(v-fit[:,None,None]*r)/max(np.linalg.norm(fit[:,None,None]*r),1e-30)
    return dict(rms=float(np.linalg.norm(v-r)/np.linalg.norm(r)),per_vector_rms=per_vector,
                min_gain_db=float(np.min(20*np.log10(abs(fit)+1e-30))),
                mean_gain_db=float(20*np.log10(abs(np.mean(fit))+1e-30)),
                max_phase_deg=float(np.max(abs(np.angle(fit,deg=True)))),fitted_rms=float(shape_err),
                absolute_rms=absolute.tolist())


def collect(parts,port,d,sim,fs,route):
    T=port.word_ps
    R,fold=port.rails,port.teeth//d.rows
    slot=route['slot_ps'];issue=route['issue_ns']*1000
    t,gate,_=output_clock(R,fold,slot,issue,d.gate_mm,d.gate_width,word=T)
    rel=np.arange(R)*fold+fold-1
    value=np.zeros((sim.calls,R,3*fs),complex)
    foreign=np.zeros_like(value)
    half=sim.words//2
    for r in range(R):
        for o in range(fold):
            for a in range(fold):
                wave=np.pad(parts[r,o,a],((0,0),(0,fs)))
                wave=interleave(wave,port.row_carrier(a,d.conjugate_output)%fold,fold,fs,d.filter_phase,d.filter_delay_fs,port.word_ps)
                wave=disperse(wave,fs,port.slots,d.output_beta2,(fold-1-a)*slot*.299792458/2.2,T)
                arrival=(r*fold+o+fold-1-a)*slot
                for dst in range(R):
                    delta=arrival-rel[dst]*slot
                    extent=(half+4)*T
                    for lag in range(int(np.ceil((-extent-delta)/issue)),int(np.floor((extent-delta)/issue))+1):
                        idx=(half-1)*fs-round((delta+lag*issue)/T*fs)
                        left=max(0,-idx);right=min(3*fs,wave.shape[-1]-idx)
                        if left>=right:continue
                        path=wave[:,idx+left:idx+right]
                        if lag:path=np.roll(path,-lag,axis=0)
                        # Output loss that belongs to the actual delay rather than
                        # refunded to the intended route if a different port wins.
                        adjust=10**((route['output_db'][r*fold+o]-route['output_db'][dst*fold+a])/20)
                        value[:,dst,left:right]+=path*adjust
                        if lag or r!=dst or o!=a:foreign[:,dst,left:right]+=path*adjust
    local=np.arange(3*fs)/fs*T-T
    fields=np.asarray([np.interp(local+rel[r]*slot,t,gate[r],period=issue) for r in range(R)])
    shutters=gate_samples(R,fs,d.gate_mm,d.gate_width,T)
    fields/=shutters
    deskew=(R-1-np.arange(R))*fold*slot*.299792458/2.2
    value=disperse(value*fields,fs,port.slots,d.output_beta2,deskew,T)
    foreign=disperse(foreign*fields,fs,port.slots,d.output_beta2,deskew,T)
    if d.gate_position in ('before','both'):
        value*=shutters;foreign*=shutters
    return value,float(np.linalg.norm(foreign)/max(np.linalg.norm(value-foreign),1e-20))


_CONTEXT=None


def bind(context):
    global _CONTEXT
    _CONTEXT=context


def solve(job):
    port,d,sim,s,circuit,waves,front_gain,out_gain,route,stage_seed,tap,loop_cal,input_pilots=_CONTEXT
    T=port.word_ps
    step,lo,hi=job
    if waves.ndim==4:waves=waves[lo//(d.rows//d.front_groups)]
    rail,rows,k=circuit.schedule(step)
    rows,k=rows[lo:hi],k[lo:hi]
    o=step%circuit.fold
    scale=10**(-route['input_db'][step]/20)/np.sqrt(port.size/d.signal_reuse)
    if d.input_replay=='return':
        scale=10**(-route['input_db'][step]/20)*np.sqrt(d.read_tap/route['spatial_signal_copies'])
    output=10**(-route['output_db'][step]/20)
    target=circuit.optical_matrix[rows].reshape(len(rows),port.rails,port.teeth).transpose(1,0,2).conj()
    output_response=out_gain[k] if d.conjugate_output else out_gain[k].conj()
    weight=target*10**(d.mask_trim_db/20)/(front_gain.conj()[None,None,:]*output_response[None,:,None]*output)
    conjugates_after_delay=d.share_output and not d.conjugate_output
    delay=(circuit.fold-1-o+(1-2*int(conjugates_after_delay))*(port.rails-1-rail)*circuit.fold)*route['slot_ps']*.299792458/2.2
    if d.output_beta2:
        omega=2*np.pi*(k-(port.slots-1)/2)/T
        weight/=np.exp(.5j*1e-6*d.output_beta2*delay*omega**2)[None,:,None]
    if loop_cal is not None:
        weight=weight/loop_cal[step,:,None,:].conj()
    fs=waves.shape[-1]//3
    distance=(0 if d.input_replay=='return' else step)*route['slot_ps']*.299792458/2.2+(np.arange(port.rails)%(d.partial_depth or port.rails))*d.matrix_length*2.281/2.2
    if d.input_beta2:
        om=2*np.pi*(np.fft.fftfreq(3*fs,1/fs)-(port.slots-1)/2)/T
        transfer=np.exp(.5j*1e-6*d.input_beta2*distance[:,None]*om**2)
        step_waves=np.fft.ifft(np.fft.fft(waves,axis=-1)*transfer,axis=-1)
        low=2*np.pi*(port.active-(port.slots-1)/2)/T
        weight=weight/np.exp(-.5j*1e-6*d.input_beta2*distance[:,None,None]*low**2)
    else:step_waves=waves
    if tap is not None:
        step_waves=step_waves*tap[step]
        weight=weight/np.mean(tap[step,fs:2*fs]).conj()
    traces,meter=simulate_paths(port,s,rows,k,circuit.fold,o,weight,step_waves,scale,stage_seed+step*1019+lo,
                                d.gap,route['taps'],sim.noise,input_pilots,layout_seed=stage_seed)
    meter["spontaneous_photons"]*=output**2
    return rail,o,k,traces*output,meter


def stage(port,d,sim,stage_seed,matrix,incident,checkpoint=None,*,input_bins=0,output_bins=0):
    clock=time.monotonic(); rng=np.random.default_rng(stage_seed)
    gain=Gain(gap=d.gap,guard=d.gain_guard,coupling=d.gain_coupling,reads=d.reuse,brightness=d.brightness,
              return_db=d.return_db,loading=d.gain_loading,fs_multiple=sim.fs_multiple,filter_order=d.order,
              filter_extra=d.filter_extra,filter_type=d.filter_type,fir_taps=d.fir_taps,roll=d.roll,feed_mode=d.feed_mode,reference_phase=.015 if sim.noise else 0.,loop_phase=.009 if sim.noise else 0.)
    count=d.output_guide_count
    if count>1:
        fractions=([d.output_split,1-d.output_split] if count==2 and d.output_split
                   else [1/count]*count)
        settings=[replace(gain,db=d.output_db*fraction,
                          length=d.out_length if i==count-1 else d.out_first_length)
                  for i,fraction in enumerate(fractions)]
        converter=None if d.conjugate_output else (0 if d.conjugate_first else count-1)
        out=GainChain(port,settings,converter,stage_seed,sim.noise)
        remaining=d.output_db
        for i,cell in enumerate(out.cells):
            cell.fit_feed(10**(-remaining/10),stage_seed+110287+64*i)
            remaining-=cell.setting.db
    elif count:
        out=Sideband(port,replace(gain,db=d.output_db,length=d.out_length),not d.conjugate_output,stage_seed,sim.noise)
        out.fit_feed(10**(-d.output_db/10),stage_seed+110287)
    else:
        out=PassiveOutput(port,gain,stage_seed)
    gout=out.clean_transfer()
    if d.front_groups>1 and (not d.front_db or d.input_replay!='butterfly' or d.rows%(d.front_groups*d.signal_reuse)):
        raise ValueError('The spatial preamplifier bank must divide the passive input copies.')
    if d.front_db>0:
        front=Sideband(port,replace(gain,db=d.front_db,length=d.front_length),False,stage_seed+113,sim.noise)
        from routing_complex import CARDS
        split=10**(-np.log2(d.front_groups)*CARDS['low']['coupler_db']/20)/np.sqrt(d.front_groups)
        front.m*=d.front_groups
        front.fit_feed(split**2,stage_seed+87037)
        gin=front.clean_transfer()[port.active]
        if d.front_groups==1:waves=front.apply(incident)
        else:
            shape=(sim.calls,d.front_groups,port.rails,incident.shape[-1])
            arms=np.broadcast_to(incident[:,None]*split,shape).copy()
            if sim.noise:
                vacuum=front.vacuum_field(shape)
                # Vacuum entering the orthogonal splitter ports. The common
                # input already carries its own vacuum fluctuation.
                arms+=vacuum-np.mean(vacuum,axis=1,keepdims=True)
                loss=max(0.,1-d.front_groups*split**2)
                arms+=np.sqrt(loss/d.front_groups)*front.vacuum_field(incident.shape)[:,None]
            observed=front.apply(arms.reshape(sim.calls,-1,incident.shape[-1]))
            waves=(observed.reshape(shape)/split).transpose(1,0,2,3)
        fm=front.meter()
    else:
        gin=np.ones(port.teeth);waves=incident
        fm=dict(cold_pj=0.,hot_pj=0.,amortized_pj=0.,peak_w=0.)
    calibration=None;input_pilots=None
    coded=matrix
    g_program=gout;f_program=gin
    if d.end_cal in ('matrix','temporal','loaded'):
        def transfer(device,power,seed):
            if d.end_cal=='loaded':return loaded_pilots(device,power,seed,d.pilot_blend)
            return pilots(device)
        if count:
            linear,conjugating,_,_=transfer(out,10**(-d.output_db/10),stage_seed+761831)
            G,wrong=(linear,conjugating) if d.conjugate_output else (conjugating,linear)
        else:
            G=np.eye(port.teeth);wrong=np.zeros_like(G)
        left,condition_out=regularized_inverse(G)
        if d.front_db>0:
            F,wrong_front,input_basis,_=transfer(front,split**2,stage_seed+785057)
            right,condition_in=regularized_inverse(F)
            input_pilots=input_basis if d.end_cal in ('temporal','loaded') else None
            if input_pilots is not None:
                input_pilots=input_pilots/gin[:,None]
                right=np.diag(1/gin)
        else:
            F=right=np.eye(port.teeth);condition_in=1.;wrong_front=np.zeros_like(F)
        blocks=matrix.reshape(port.rails,port.teeth,port.rails,port.teeth)
        left_program=left.conj() if d.conjugate_output else left[::-1]
        coded=np.einsum('ab,rbsj,jk->rask',left_program,blocks,right,optimize=True).reshape(matrix.shape)
        g_program=np.ones_like(gout);f_program=np.ones_like(gin)
        calibration=dict(input_condition=condition_in,output_condition=condition_out,
                         input_unwanted_conjugate=float(np.linalg.norm(wrong_front)/np.linalg.norm(F)))
        calibration['output_unwanted_conjugate' if d.conjugate_output else 'output_unwanted_linear']=float(np.linalg.norm(wrong)/np.linalg.norm(G))
    circuit=RowMultiplier(coded,port,d.rows,conjugate_output=d.conjugate_output)
    s=Section(length=d.matrix_length,material=d.material,hold=d.hold,release=d.release,pad_ps=d.pad_ps,
              coupling=d.matrix_coupling,return_db=d.return_db,pump_gdd=d.pump_gdd,return_phase=d.return_phase,reads=d.reuse,brightness=d.brightness,iterations=sim.iterations,
              nodes=sim.nodes,periods=sim.periods,words=sim.words,phase_rad=d.phase_rad,qpm_error=d.qpm_error,residual_gdd=d.residual_gdd,signal_reuse=d.signal_reuse,collect_signal=d.input_replay=="return",roll=d.roll,partial_depth=d.partial_depth,
              weight_bits=d.weight_bits,weight_amplitude_rms=d.weight_amplitude_rms,weight_phase_rms=d.weight_phase_rms,
              paired_pumps=d.paired_pumps,pair_insertion_db=d.pair_insertion_db,pair_extinction_db=d.pair_extinction_db,
              pair_dgd_ps=d.pair_dgd_ps,pair_phase_rms=d.pair_phase_rms,conjugate_output=d.conjugate_output,
              mode_extinction_db=d.mode_extinction_db,mode_loss_db=d.mode_loss_db,
              input_offset_bins=input_bins,output_offset_bins=output_bins)
    rargs=(port,d.rows,d.matrix_length,d.slot_words,d.min_issue_ns,d.gate_mm,d.gate_width,d.input_replay,d.hold)
    def resources(allocation):
        return routing(*rargs,allocation=allocation,front=d.front_db>0,out_length=d.out_length,front_length=d.front_length,signal_reuse=d.signal_reuse,burst=d.burst,read_tap=d.read_tap,loop_gain_db=d.loop_gain_db,loop_gain_length=d.loop_gain_length,partial_depth=d.partial_depth,front_groups=d.front_groups,output_gain=bool(count))
    route=resources('low');component=resources('component')
    for rec in (route,component):
        rec['physical_output_converters']=port.rails if count and not d.conjugate_output else 0
        rec['output_gain_guides']=port.rails*count
    if d.conjugate_output:
        from routing_complex import CARDS
        for label,rec in (('low',route),('component',component)):
            # Allow two 440 µm polarization-routing devices per weighted guide,
            # in addition to the archived guide access and output mode landing.
            count_modes=2*rec['matrix_guides']
            extra=count_modes*.44*CARDS[label]['width_mm']
            rec['mode_routing_devices']=count_modes
            rec['site_breakdown_mm2']['mode_routing']=extra
            rec['sites_mm2']+=extra
    if count>1:
        from routing_complex import CARDS
        for label,rec in (('low',route),('component',component)):
            a=CARDS[label]
            added=port.rails*(count-1)
            extra=added*(a['area_per_restorer_mm2']+2*.75+2*a['landing_mm2']+max(0,d.out_first_length-4.8)*a['width_mm'])
            rec['sites_mm2']+=extra;rec['site_breakdown_mm2']['additional_output_gain_stages']=extra
            rec['amplifier_guides']+=added;rec['total_guides']+=added;rec['pump_ports']+=2*added
            rec['four_edge_port_floor_mm2']=(.127*(rec['pump_ports']+2*port.rails)/4)**2
    if d.share_output:
        from shared_output import resources as shared_resources
        shared_resources(route,component,port,d)
    if d.paired_pumps:
        from pump_pair import resources as pair_resources
        pair_resources(route,component,port,d)
    tap=None
    if d.input_replay in ('tap','hybrid'):
        burst=d.burst if d.input_replay=='hybrid' else 1
        tap,energy=tap_waveforms(port,circuit.steps//burst,route['slot_ps']*burst,route['issue_ns']*1000,d.gate_mm,d.tap_width,out.fs)
        tap=np.repeat(tap,burst,axis=0)
        route['input_rf_pj']=energy
    loop=None;loop_cal=None;loop_rms=[];loop_amp=None
    initial=waves
    if d.input_replay=='return':
        from return_loop import InputReturn
        loop=InputReturn(port,d,sim,route,out.fs,stage_seed+38821)
        if d.loop_gain_db>0:
            loop_amp=Sideband(port,replace(gain,db=d.loop_gain_db,length=d.loop_gain_length),False,stage_seed+98723,sim.noise)
        if loop_amp:loop_amp.fit_feed(10**(d.front_db/10)*np.mean(abs(loop.mean)**2),stage_seed+219037)
        loop_cal=loop.linear_calibration(circuit.steps,loop_amp)
        shared=multiprocessing.RawArray('d',2*int(np.prod(waves.shape)))
        waves=np.frombuffer(shared,dtype=complex).reshape(initial.shape)
        waves[:]=initial
    ctx=(port,d,sim,s,circuit,waves,f_program,g_program,route,stage_seed,tap,loop_cal,input_pilots)
    fold=circuit.fold
    parts=np.zeros((port.rails,fold,fold,sim.calls,sim.words*out.fs),complex)
    cold=hot=peak=depletion=drift=cal_error=backaction=programming_error=0.
    spontaneous=np.zeros((port.rails,port.slots))
    unit=d.signal_reuse*(2 if d.paired_pumps else 1)
    if d.rows%(d.front_groups*unit):raise ValueError('The row bank must contain complete paired pump branches.')
    chunk=min(d.rows//d.front_groups,max(unit,sim.chunksize//unit*unit))
    jobs=[(st,lo,min(lo+chunk,d.rows)) for st in range(circuit.steps)
          for lo in range(0,d.rows,chunk)]
    save_steps=checkpoint is not None and loop is None
    if save_steps and checkpoint.exists():
        with np.load(checkpoint,allow_pickle=False) as previous:
            parts[:]=previous['parts'];spontaneous[:]=previous['spontaneous']
            cold,hot,peak,depletion,drift,cal_error,backaction,programming_error=map(float,previous['meters'])
            jobs=[j for j in jobs if j[0]>=int(previous['next_step'])]
    with ProcessPoolExecutor(sim.workers,mp_context=multiprocessing.get_context('fork'),initializer=bind,initargs=(ctx,)) as pool:
        groups=([j for j in jobs if j[0]==st] for st in range(circuit.steps)) if loop else (jobs,)
        for st,group in enumerate(groups):
            returned=np.zeros_like(waves) if loop else None
            for index,(r,o,k,traces,meter) in enumerate(pool.map(solve,group),1):
                spontaneous[r,k]=meter["spontaneous_photons"]
                parts[r,o]+=traces
                cold+=meter['cold_pj'];hot+=meter['hot_pj']
                backaction=max(backaction,meter["signal_backaction"])
                peak=max(peak,meter['peak_w']);depletion=max(depletion,abs(meter['depletion_fraction']))
                drift=max(drift,meter['return_field_drift']);cal_error=max(cal_error,meter['calibration_relative_error'])
                programming_error=max(programming_error,meter['programming_relative_error'])
                if loop:returned+=meter['residual_signal']
                if save_steps and index%int(np.ceil(d.rows/chunk))==0:
                    from checkpoint import save as save_checkpoint
                    save_checkpoint(checkpoint,parts=parts,spontaneous=spontaneous,next_step=r*fold+o+1,
                                    meters=[cold,hot,peak,depletion,drift,cal_error,backaction,programming_error])
            if loop and st<circuit.steps-1:
                new=loop.apply(waves,returned,loop_amp)
                ideal_core=analyze(initial,port.slots,d.roll)[...,port.active]*loop_cal[st+1]
                measured=analyze(new,port.slots,d.roll)[...,port.active]
                loop_rms.append(float(np.linalg.norm(measured-ideal_core)/max(np.linalg.norm(ideal_core),1e-30)))
                waves[:]=new
    shared_context=None
    if d.share_output:
        from shared_output import capture
        raw,shared_context=capture(parts,port,d,sim,out.fs,route);foreign=None
    else:raw,foreign=collect(parts,port,d,sim,out.fs,route)
    observed_period=None
    if sim.full_period and not d.share_output:
        from period_check import full_period
        observed_period=full_period(parts,port,d,sim,out.fs,route)
    if sim.noise:
        raw+=out.vacuum_field(raw.shape)*np.sqrt(1+d.shot_excess)
        # Sample the excess above native half-photon vacuum. Shared incident
        # shot noise also propagates; this slightly overcounts the shared part.
        thermal=complex_normal(rng,(sim.calls,port.rails,port.slots))*np.sqrt(spontaneous/d.brightness)
        raw+=synthesize(thermal,out.fs,d.roll)
    emitted=out.apply(raw);om=out.meter()
    if d.share_output:
        from shared_output import release
        cold_filter=unpumped_transfer(out) if d.conjugate_output and count else None
        emitted,observed_period=release(emitted,port,d,sim,out.fs,route,shared_context,cold_filter)
        # One guide with separate circulating pump packets in successive slots.
        om['physical_guides']=count;om['time_slots']=port.rails
    elif d.gate_position in ('after','both'):
        shutters=gate_samples(port.rails,out.fs,d.gate_mm,d.gate_width,port.word_ps)
        emitted=emitted*shutters
        if sim.noise:emitted+=out.vacuum_field(emitted.shape)*np.sqrt(np.maximum(0.,1-abs(shutters)**2))
        if d.gate_position=='both':
            from gates import field_trace
            route['output_rf_pj']+=port.rails/2*field_trace(d.gate_mm,d.gate_width,2)[2]['wall_pj']
            # A second shutter includes its physical guide and insertion.
            loss=10**(-(.15+d.gate_mm*.15/10)/20)
            emitted*=loss
            extra=port.rails*d.gate_mm
            route['sites_mm2']+=extra*.11;component['sites_mm2']+=extra*.25
            route['eo_sites']+=port.rails
            route['site_breakdown_mm2']['second_shutters']=extra*.11
    costs=dict(matrix=(cold+(d.reuse-1)*hot)/d.reuse,input_amplifier=fm['amortized_pj'],
               output_converter=om['amortized_pj'],input_RF=route['input_rf_pj'],output_RF=route['output_rf_pj'])
    if loop_amp:
        # One fixed pump setting on every circulating visit. A reservation per
        # matrix slot is conservative for a pump that can span multiple slots.
        costs['return_amplifier']=(circuit.steps-1)*loop_amp.meter()['amortized_pj']
    costs={key:float(pj*1000/port.size**2) for key,pj in costs.items()}
    route={k:v for k,v in route.items() if k not in ('input_db','output_db')}
    route['component_mm2']=component['sites_mm2']
    data=port.decode(analyze(incident,port.slots,d.roll))
    if d.conjugate_output:
        expected=port.encode((data@matrix.T).conj())/gout
    else:
        expected=port.encode(data@matrix.T)[...,::-1].conj()/gout.conj()
    raw_modes=analyze(raw,port.slots,d.roll)
    raw_metrics=metrics(raw_modes,expected)
    if d.front_db>0:
        expected_front=data.reshape(sim.calls,port.rails,port.teeth)*gin
        observed_front=analyze(initial,port.slots,d.roll)[...,port.active]
        if d.front_groups>1:
            observed_front=observed_front.transpose(1,0,2,3).reshape(sim.calls,-1,port.teeth)
            expected_front=np.tile(expected_front,(1,d.front_groups,1))
        front_metrics=metrics(observed_front,expected_front)
    else:front_metrics=None
    if observed_period and 'before_gain_outside_three_words' in observed_period:
        observed_period['unamplified_outside_to_desired_energy']=observed_period['before_gain_outside_three_words']/max(float(np.sum(abs(data@matrix.T)**2)),1e-30)
    if d.conjugate_output:
        om['function']='phase-preserving through gain' if count else 'passive'
        costs['output_amplifier']=costs.pop('output_converter')
    stats=dict(full_issue=observed_period,port_calibration=calibration,before_converter_coordinates=raw_metrics,front_coordinates=front_metrics,fj_per_cmac=sum(costs.values()),energy_fj_per_cmac=costs,matrix_cold_pj=cold,matrix_hot_pj=hot,
               matrix_peak_w=peak,depletion=depletion,return_drift=drift,signal_backaction=backaction,calibration_error=cal_error,programming_error=programming_error,
               mean_matrix_spontaneous_photons=float(np.mean(spontaneous[:,port.active])),max_matrix_spontaneous_photons=float(np.max(spontaneous)),return_input_relative_errors=loop_rms,return_amplifier=(loop_amp.meter() if loop_amp else None),foreign_rms=foreign,input_amplifier=fm,output_converter=om,resources=route,seconds=time.monotonic()-clock)
    return emitted,stats


def run(d,sim):
    rng=np.random.default_rng(sim.seed)
    mats=[]
    for _ in range(sim.stages):
        if sim.challenge=='dense':w=complex_normal(rng,(d.size,d.size))/np.sqrt(d.size)
        elif sim.challenge=='unitary':w=np.linalg.qr(complex_normal(rng,(d.size,d.size)))[0]
        elif sim.challenge=='identity':w=np.eye(d.size,dtype=complex)
        elif sim.challenge=='phase_permutation':w=np.eye(d.size,dtype=complex)[rng.permutation(d.size)]*np.exp(2j*np.pi*rng.random(d.size))
        elif sim.challenge=='coherent_row':w=np.fft.fft(np.eye(d.size))/np.sqrt(d.size)
        else:raise ValueError(sim.challenge)
        mats.append(w)
    x=complex_normal(rng,(sim.calls,d.size))*sim.input_amplitude
    if sim.input_pattern=='concentrated':
        x[:]=0;inds=rng.choice(d.size,sim.calls,replace=True)
        x[np.arange(sim.calls),inds]=np.sqrt(d.size)*np.exp(2j*np.pi*rng.random(sim.calls))*sim.input_amplitude
    elif sim.input_pattern=='matched_row':
        jj=rng.choice(d.size,sim.calls,replace=True)
        x=mats[0][jj].conj();x=x*(np.sqrt(d.size)*sim.input_amplitude/np.linalg.norm(x,axis=1))[:,None]
    elif sim.input_pattern=='equal_phase':x[:]=sim.input_amplitude*np.exp(2j*np.pi*rng.random((sim.calls,1)))
    elif sim.input_pattern=='cancel_reference':
        port=Port(d.size,d.width,spacing_ghz=d.pitch_ghz,phase_reference=d.phase_reference)
        x[:]=sim.input_amplitude*np.exp(2j*np.pi*rng.random((sim.calls,1)))*np.tile(port.reference.conj(),port.rails)
    elif sim.input_pattern=='rotations':
        x=np.asarray([(1j**i)*x[i//4] for i in range(sim.calls)])
    elif sim.input_pattern!='dense':raise ValueError(sim.input_pattern)
    if sim.challenge=='coherent_row':x[0]=sim.input_amplitude
    return propagate(mats,x,d,sim,rng=rng)[0]


def propagate(matrices,inputs,d,sim,*,rng=None):
    """Run user-supplied complex matrices, then return receipts, combs and time samples.

    Leading input rows are independent vectors. Matrix k+1 receives the actual
    waveform emitted by matrix k. For alternating bands the receipt records the
    carrier offset of each envelope. The conjugated-output operation is applied
    separately to each supplied matrix and its actual incident field.
    """
    physical_port=Port(d.size,d.width,spacing_ghz=d.pitch_ghz)
    port=replace(physical_port,phase_reference=d.phase_reference)
    fs=port.slots*sim.fs_multiple
    x=np.atleast_2d(np.asarray(inputs,dtype=complex))
    mats=np.asarray(matrices,dtype=complex)
    if mats.ndim==2:mats=mats[None]
    if x.ndim!=2 or not len(x) or x.shape[-1]!=d.size:raise ValueError('Expected a vector or a batch of N complex coordinates.')
    if mats.ndim!=3 or not len(mats) or mats.shape[1:]!=(d.size,d.size):raise ValueError('Expected one or more N by N complex matrices.')
    if not (np.isfinite(x).all() and np.isfinite(mats).all()):raise ValueError('Optical data and weights must be finite.')
    if rng is None:rng=np.random.default_rng(sim.seed)
    sim=replace(sim,calls=len(x),stages=len(mats))
    trims = np.asarray(sim.stage_mask_trim_db, dtype=float)
    if trims.ndim != 1 or (trims.size and (trims.size != len(mats) or not np.isfinite(trims).all())):
        raise ValueError('Supply one finite weight-pump trim in dB per optical stage.')
    from checkpoint import directory,save as save_checkpoint
    cache=directory(asdict(d),asdict(sim),mats,x)
    ideal=x
    raw=synthesize(port.encode(x),fs,d.roll)
    offset=port.slots-1+2*d.gap if d.alternate_bands else 0
    if offset and fs<2*offset+port.slots:
        raise ValueError('Increase fs_multiple to resolve the neighboring band and the leaked signal.')
    if sim.noise:
        raw+=complex_normal(rng,raw.shape)*np.sqrt(fs/(2*d.brightness))
    stages=[]
    for st,weight in enumerate(mats):
        stage_design = replace(d, mask_trim_db=float(trims[st])) if trims.size else d
        local=port.decode(analyze(raw,port.slots,d.roll))
        intended_coords=local@weight.T
        if d.conjugate_output:intended_coords=intended_coords.conj()
        intended=synthesize(port.encode(intended_coords),fs,d.roll)
        finished=cache/f'stage-{st}.npz' if cache else None
        if finished and finished.exists():
            with np.load(finished,allow_pickle=False) as previous:
                raw=previous['field'];metrics0=json.loads(str(previous['receipt'].item()))
        else:
            partial=cache/f'matrix-{st}.npz' if cache else None
            raw,metrics0=stage(physical_port,stage_design,sim,sim.seed+7027*st,port.physical_matrix(weight,d.conjugate_output),raw,partial,
                               input_bins=(st%2)*offset,output_bins=((st+1)%2)*offset)
            if finished:save_checkpoint(finished,field=raw,receipt=json.dumps(metrics0))
        ideal=ideal@weight.T
        if d.conjugate_output:ideal=ideal.conj()
        target=synthesize(port.encode(ideal),fs,d.roll)
        coords=port.decode(analyze(raw,port.slots,d.roll))
        target_energy=float(np.sum(abs(target)**2))
        metrics0.update(optical_field=metrics(raw,target),stage_transfer=metrics(raw,intended),
                        coordinates=metrics(coords[:,None,:],ideal[:,None,:]),
                        guard_energy_ratio=float((np.sum(abs(raw[...,:fs])**2)+np.sum(abs(raw[...,2*fs:])**2))/target_energy) if target_energy else None)
        if d.conjugate_output:
            metrics0.update(operation='conj(Ax)',input_band_offset_ghz=st%2*offset*d.pitch_ghz,
                            output_band_offset_ghz=(st+1)%2*offset*d.pitch_ghz)
        if trims.size:
            metrics0['weight_pump_trim_db'] = stage_design.mask_trim_db
        stages.append(metrics0)
    return dict(design=asdict(d),simulation=asdict(sim),stages=stages),analyze(raw,port.slots,d.roll),raw


if __name__=='__main__':
    p=argparse.ArgumentParser()
    design_args=p.add_mutually_exclusive_group()
    design_args.add_argument('--design',default='{}',help='Design settings as a JSON object.')
    design_args.add_argument('--design-file',type=Path,help='Read a saved design JSON or a complete optical receipt.')
    p.add_argument('--conjugate-output',action='store_true',help='Program weighted DFG for conj(Ax) directly in output tooth order.')
    p.add_argument('--simulation',default='{}')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--matrix',type=Path,action='append',help='One complex .npy matrix per optical stage, in order.')
    p.add_argument('--input',type=Path,help='Complex .npy vector or batch.')
    p.add_argument('--fields',type=Path,help='Save native complex coordinates, combs and complete waveforms for supplied inputs.')
    a=p.parse_args()
    opts=json.loads(a.design_file.read_text()) if a.design_file else json.loads(a.design)
    if 'design' in opts:opts=opts['design']
    if a.conjugate_output:opts['conjugate_output']=True
    sim=Simulation(**json.loads(a.simulation))
    if bool(a.matrix)!=bool(a.input) or (a.fields and not a.input):p.error('Supply --matrix and --input together for data replay.')
    if a.input:
        x=np.load(a.input,allow_pickle=False)
        opts.setdefault('size',x.shape[-1]);d=Design(**opts)
        mats=[np.load(path,allow_pickle=False) for path in a.matrix]
        res,combs,waves=propagate(mats,x,d,replace(sim,challenge='supplied',input_pattern='supplied'))
        if a.fields:
            port=Port(d.size,d.width,spacing_ghz=d.pitch_ghz,phase_reference=d.phase_reference);a.fields.parent.mkdir(parents=True,exist_ok=True)
            offset=res['stages'][-1].get('output_band_offset_ghz',0.)
            comb_key='output_combs' if offset else 'native_combs'
            np.savez_compressed(a.fields,coordinates=port.decode(combs),waveforms=waves,
                                output_band_offset_ghz=offset,**{comb_key:combs})
    else:res=run(Design(**opts),sim)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    save(a.out,res)
    print(a.out.name,[(round(s['fj_per_cmac'],2),s['optical_field']['rms'],s['stage_transfer']['mean_gain_db']) for s in res['stages']],flush=True)
