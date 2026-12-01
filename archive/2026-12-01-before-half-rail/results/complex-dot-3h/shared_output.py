"""Shared output optics ahead of the rail selector, serving successive rail words."""
import numpy as np
from routing_complex import output_clock,shared_shutter,T,CARDS


def resources(route,component,port,d):
    T=port.word_ps
    rails=port.rails;fold=port.teeth//d.rows
    gain_guides=d.output_guide_count;shutters=1+int(d.gate_position=='both')
    for label,rec in (('low',route),('component',component)):
        a=CARDS[label];remove=(rails-1)*gain_guides
        rec['total_guides']-=remove;rec['amplifier_guides']-=remove;rec['pump_ports']-=2*remove
        extra_length=max(0.,d.out_length-4.8)+(gain_guides-1)*max(0.,d.out_first_length-4.8)
        if not gain_guides:extra_length=0.
        saved=remove*(a['area_per_restorer_mm2']+2*.75+2*a['landing_mm2'])+(rails-1)*extra_length*a['width_mm']
        saved+=(rails-1)*d.gate_mm*a['switch_width_mm']+rails*(d.gate_mm+.5)*2.23/2.2*a['passive_width_mm']
        if shutters==2:saved-=d.gate_mm*a['switch_width_mm']
        rec['site_breakdown_mm2']['shared_output_savings']=-saved;rec['sites_mm2']-=saved
        rec['eo_sites']+=shutters-rails
        rec['four_edge_port_floor_mm2']=(.127*(rec['pump_ports']+2*rails)/4)**2
        rec['physical_output_converters']=int(bool(gain_guides) and not d.conjugate_output)
        rec['output_gain_guides']=gain_guides
        rec['output_pump_packets_per_guide']=rails if gain_guides else 0
    slot=route['slot_ps'];issue=route['issue_ns']*1000
    _,_,demux=output_clock(rails,fold,slot,issue,d.gate_mm,d.gate_width,True,T)
    _,_,gate=shared_shutter(rails,fold,slot,issue,d.gate_mm,d.gate_width,T)
    route['output_rf_pj']=demux+shutters*gate


def place(bus,wave,start):
    samples=bus.shape[-1]
    for k in range(start//samples,(start+wave.shape[-1]-1)//samples+1):
        lo=max(0,k*samples-start);hi=min(wave.shape[-1],(k+1)*samples-start)
        bus[:,start+lo-k*samples:start+hi-k*samples]+=np.roll(wave[:,lo:hi],k,axis=0)


def cut(bus,start,length):
    result=np.zeros((len(bus),length),complex)
    samples=bus.shape[-1]
    for k in range(start//samples,(start+length-1)//samples+1):
        lo=max(0,k*samples-start);hi=min(length,(k+1)*samples-start)
        result[:,lo:hi]=np.roll(bus[:,start+lo-k*samples:start+hi-k*samples],-k,axis=0)
    return result


def post_loss(port,d,route):
    fold=port.teeth//d.rows
    return (port.rails-1-np.arange(port.rails))*fold*route['slot_ps']*.299792458/2.2*.036/10 + np.log2(port.rails)*(.15+d.gate_mm*.15/10)


def capture(parts,port,d,sim,fs,route):
    from transport import interleave,disperse
    T=port.word_ps
    r,fold=port.rails,port.teeth//d.rows
    slot=round(route['slot_ps']/T*fs);issue=route['issue_ns']*1000;total=round(issue/T*fs)
    rel=(np.arange(r)*fold+fold-1)*slot
    downstream=post_loss(port,d,route)
    tc,shutter,_=shared_shutter(r,fold,route['slot_ps'],issue,d.gate_mm,d.gate_width,T)
    gate=np.interp(np.arange(total)*T/fs,tc,shutter,period=issue)
    bus=np.zeros((sim.calls,total),complex)
    for rr in range(r):
        for o in range(fold):
            for a in range(fold):
                w=np.pad(parts[rr,o,a],((0,0),(0,fs)))
                w=interleave(w,port.row_carrier(a,d.conjugate_output)%fold,fold,fs,d.filter_phase,d.filter_delay_fs,T)
                w=disperse(w,fs,port.slots,d.output_beta2,(fold-1-a)*route['slot_ps']*.299792458/2.2,T)
                # The source receipt includes its intended native destination.
                # That insertion is instead applied after the converter.
                w*=10**(downstream[rr]/20)
                place(bus,w,(rr*fold+o+fold-1-a)*slot-sim.words//2*fs)
    if d.gate_position in ('before','both'):bus*=gate
    samples=np.stack([cut(bus,i-fs,3*fs) for i in rel],axis=1)
    # A through or passive output also passes incident light between pump pulses.
    # Preserve that part of the full bus for release, including adjacent vectors.
    background=None
    if d.conjugate_output:
        background=bus.copy()
        for r,i in enumerate(rel):place(background,-samples[:,r],i-fs)
    return samples,(rel,total,gate,downstream,background)


def release(emitted,port,d,sim,fs,route,ctx,passive_transfer=None):
    from transport import disperse
    T=port.word_ps
    rel,total,gate,downstream,background=ctx
    rails,fold=port.rails,port.teeth//d.rows
    t,tree,_=output_clock(rails,fold,route['slot_ps'],route['issue_ns']*1000,d.gate_mm,d.gate_width,True,T)
    period_time=np.arange(total)*T/fs
    bus=np.zeros((sim.calls,total),complex) if background is None else background.copy()
    if background is not None and passive_transfer is not None:
        # Apply the cold-guide response to the entire circular train of guard
        # samples. Its impulse response also contributes inside the read windows.
        from scipy.signal import resample
        h=resample(passive_transfer,bus.size)
        bus=np.fft.ifft(np.fft.fft(bus.ravel())*h).reshape(bus.shape)
    if fold*route['slot_ps']+1e-6<3*T:
        raise ValueError('Consecutive three-word converter records overlap; increase slot interval.')
    for r,center in enumerate(rel):place(bus,emitted[:,r],center-fs)
    if d.gate_position in ('after','both'):bus*=gate
    answer=[];outside=0.;inside=0.
    for r,center in enumerate(rel):
        full=bus*np.interp(period_time,t,tree[r],period=route['issue_ns']*1000)*10**(-downstream[r]/20)
        length=(rails-1-r)*fold*route['slot_ps']*.299792458/2.2
        post=disperse(full,fs,port.slots,d.output_beta2,length,T)
        if d.gate_position=='both':post*=10**(-(.15+d.gate_mm*.15/10)/20)
        x=cut(post,center-fs,3*fs);answer.append(x)
        ix=(np.arange(total)-center+total//2)%total-total//2
        outside+=np.vdot(post[:,(ix< -fs)|(ix>=2*fs)],post[:,(ix< -fs)|(ix>=2*fs)]).real
        inside+=np.vdot(x[:,fs:2*fs],x[:,fs:2*fs]).real
    return np.stack(answer,axis=1),dict(after_routing_outside_to_native_core=float(outside/max(inside,1e-30)),
                                       sampled_whole_period_ps=route['issue_ns']*1000)
