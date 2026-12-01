"""Finite optical propagation of a bank of row paths on a single weight step."""
from dataclasses import dataclass
from copy import copy
import sys
import numpy as np
from scipy import fft
from guide_search import ARCHIVE, CARDS, LOW, PITCH, T
sys.path.insert(0,str(ARCHIVE/'eight-rail-dot-1h/section'))
from bus import Config,Propagator,to_time,to_spectrum,E_PH
from calibrate import adjoint
from readout import normalized_delay_response
from rows import mismatch
from pulse import envelope


@dataclass(frozen=True)
class Section:
    length: float=9.
    material: str=LOW
    hold: float=2.
    release: float=1.02
    pad_ps: float=1.5
    handoff_db: float=.15
    coupling: float=.74
    return_db: float=1.7
    pump_gdd: float=0.
    return_phase: float=0.
    reads: int=96
    brightness: float=500000.
    iterations: int=4
    nodes: int=12
    periods: int=7
    words: int=5
    phase_rad: float=.008
    qpm_error: float=0.
    residual_gdd: bool=True
    signal_reuse: int=1
    signal_handoff_db: float=.15
    collect_signal: bool=False
    partial_depth: int=0
    roll: float=0.
    weight_bits: int=0
    weight_amplitude_rms: float=0.
    weight_phase_rms: float=0.
    paired_pumps: bool=False
    pair_insertion_db: float=1.
    pair_extinction_db: float=20.
    pair_dgd_ps: float=.025
    pair_phase_rms: float=.025
    conjugate_output: bool=False
    mode_extinction_db: float=20.
    mode_loss_db: float=.5
    input_offset_bins: int=0
    output_offset_bins: int=0


def shifted_operator(port,s,fs,centers,separation,input_offset=0.):
    card=CARDS[s.material]
    M=fs*s.periods
    pitch=port.spacing_ghz/1000.
    cfg=Config(length_mm=s.length,material=s.material,nodes=s.nodes,samples=M)
    op=Propagator(cfg,mismatch(input_offset,centers+separation,card),periods=s.periods)
    op.steps*=np.sqrt(pitch/PITCH)
    # Index of the idler and pump bands shifts by the same optical detuning.
    nu=np.fft.fftfreq(M)*fs;ws=(nu+.5)*2*np.pi*pitch
    wi=ws+2*np.pi*separation
    wp=(nu+1)*2*np.pi*pitch+2*np.pi*(separation+input_offset)
    ws=ws+2*np.pi*input_offset
    op.kprime=[(card['ng_signal']-card['ng_high'])*ws/.299792458+.5e-6*card['beta2_signal_ps2_km']*ws**2,
               (card['ng_idler']-card['ng_high'])*wi/.299792458+.5e-6*card['beta2_idler_ps2_km']*wi**2,
               .5e-6*card['beta2_high_ps2_km']*wp**2]
    op.phase=[np.exp((1j*q-a)*op.dist[:,None]) for q,a in zip(op.kprime,op.loss)]
    op.phase_out=[np.exp(-1j*q*s.length) for q in op.kprime]
    if s.residual_gdd:
        # A fixed optical delay registers the group velocity at the poled
        # carrier. The curvature across the idler spectrum remains physical.
        detuned=wi[None,:]-2*np.pi*(centers+separation)[:,None]
        op.phase_out[0]=op.phase_out[0]*np.exp(.5j*1e-6*card["beta2_signal_ps2_km"]*s.length*(ws-2*np.pi*input_offset)**2)
        op.phase_out[1]=op.phase_out[1]*np.exp(.5j*1e-6*card['beta2_idler_ps2_km']*s.length*detuned**2)
    return op


def simulate_paths(port,s,rows,carriers,fold,offset,weights,input_waves,scale,seed,gap,taps,noise=True,input_pilots=None,layout_seed=0):
    """Return intermediate-band waveforms for every residue and metered pump pulses.

    weights[rail,path,tooth] is the calibrated ideal matrix row before finite
    propagation. input_waves[call,rail,sample] contains the actual field, including
    the two guard words. scale[rail] is the passive input transmission / sqrt(N).
    """
    R,D,F=port.rails,port.teeth,port.slots
    pitch=port.spacing_ghz/1000.
    word=port.word_ps
    calls,_,record=input_waves.shape
    fs=record//3;B=s.periods;M=B*fs
    if s.words%2!=1 or s.words<3 or s.hold<1: raise ValueError('Invalid collection window.')
    npath=len(rows);pi=np.arange(npath);card=CARDS[s.material]
    indices=port.active
    order=1 if s.conjugate_output else -1
    group_center=carriers+order*((fold-1)/2-offset)
    centers=(group_center-(F-1)/2)*pitch
    output_bins=s.output_offset_bins if s.conjugate_output else F-1+2*gap
    sep=output_bins*pitch
    input_offset=s.input_offset_bins*pitch
    op=shifted_operator(port,s,fs,centers,sep,input_offset)
    frequencies=(indices-(F-1)/2)*pitch
    fi=(carriers-(F-1)/2)*pitch+sep
    dk=mismatch(frequencies[None,:]+input_offset,fi[:,None],card)-op.qpm[:,None]
    al,ai,ap=op.loss
    z=s.length*(1j*dk-al-ap+ai)
    h=np.sqrt(card['eta_norm_sfg_w_inv_cm2']*(s.length/10)**2/(4*word))*np.exp(-ai*s.length)*np.expm1(z)/z
    hand=10**(-s.handoff_db/20)
    through=hand*np.exp(-ai*s.length)
    addresses=(indices[None,:]+carriers[:,None]-F)%fs
    native=(indices-F//2)%fs
    u=(np.arange(M)-fs)/fs
    t=np.arange(fs)/fs
    g=envelope(u,s.roll)
    pg=(u>=-s.pad_ps/(2*word))&(u<1+s.pad_ps/(2*word))
    receive_time=np.zeros(M,complex)
    read0=fs+round(s.release*fs)
    receive_time[read0:read0+fs]=1/fs
    fir=normalized_delay_response(s.hold,B,fs,taps)
    kernel=to_time(to_spectrum(receive_time)*fir.conj())
    carrier_wave=np.exp(2j*np.pi*(carriers[:,None]-F//2)*u)
    receive=fft.fft(kernel*carrier_wave,axis=-1)[None,:,:]
    run=s.signal_reuse
    if npath%run:raise ValueError('Complete sets of row visits must be solved together.')
    # Same-frequency TE/TM separation has a coherent through and cross port.
    # The leakage phase belongs to the fabricated guide across all weight packets.
    mode_through=1.
    if s.conjugate_output:
        ratio=10**(-s.mode_extinction_db/20)
        mode_through=10**(-s.mode_loss_db/20)/np.sqrt(1+ratio**2)
        phases=np.random.default_rng(layout_seed+53237).uniform(0,2*np.pi,(R,D//fold))
        mode_cross=mode_through*ratio*np.exp(1j*phases[:,(rows%D)//fold,None])
        receive=receive*mode_through
        h=h*mode_through
        through=through*mode_through
    def separate(native,partial,cross):
        shift=(output_bins-s.input_offset_bins)*B
        if shift:
            return (mode_through*native-cross.conj()*np.roll(partial,shift,axis=-1),
                    mode_through*partial+cross*np.roll(native,-shift,axis=-1))
        return mode_through*native-cross.conj()*partial, cross*native+mode_through*partial
    level=np.arange(npath)%run
    signal_link=10**(-s.signal_handoff_db/20)
    signal_through=signal_link*mode_through*np.exp(-al*s.length)
    forward_phase=np.exp(.5j*1e-6*card['beta2_signal_ps2_km']*s.length*(2*np.pi*frequencies)**2) if s.residual_gdd else np.ones(D)
    signal_ratio=(signal_through*forward_phase[None,:])**level[:,None]
    row_delay=(run-1-level)*s.length*2.437/2.2
    aligned=10**(-row_delay*.036/200)
    targets=weights/(scale[:,None,None]*signal_ratio.conj()[None,:,:]*aligned[None,:,None])
    if not np.all(np.isfinite(targets)):
        raise ValueError('Nonfinite programmed matrix.')
    def pump(mask):
        return to_spectrum(np.tile(to_time(mask),B)*pg)
    programmed=np.zeros((R,npath,M),complex)
    if input_pilots is not None:
        reference=input_pilots*np.exp(-2j*np.pi*(F//2)*u[:3*fs])
    fit_error=0.
    programming_error=0.
    spontaneous=np.zeros(npath)
    depth=s.partial_depth or R;groups=R//depth
    merge=10**(-.04*np.log2(groups)/20)/np.sqrt(groups)
    initial_receive=receive
    targets/=merge
    for r in range(R-1,-1,-1):
        if r%depth==depth-1:receive=initial_receive
        weak=h*through**(depth-1-r%depth)/s.hold
        mask=np.zeros((npath,fs),complex)
        mask[pi[:,None],addresses]=targets[r]/weak
        base_norm=np.linalg.norm(mask,axis=1)
        for n in range(s.iterations+1):
            pp=pump(mask)
            ds,di=adjoint(op,pp,receive)
            if input_pilots is None:
                tmp=(to_time(ds[0])*g).reshape(npath,B,fs).sum(axis=1)/B
                recovered=to_spectrum(tmp)[:,native]
            else:
                recovered=(to_time(ds[0])[:,:3*fs]@reference.conj().T)/M
            diff=targets[r]-recovered
            err=np.linalg.norm(diff)/max(np.linalg.norm(targets[r]),1e-18)
            if not np.isfinite(err) or err>20:raise FloatingPointError('Unstable loaded mask inversion.')
            if err<.001 or n==s.iterations:break
            correction=diff/weak
            limit=np.minimum(1.,base_norm/np.maximum(np.linalg.norm(correction,axis=1),1e-30))
            mask[pi[:,None],addresses]+=.82*limit[:,None]*correction
        fit_error=max(fit_error,err)
        if s.weight_bits or s.weight_amplitude_rms or s.weight_phase_rms:
            selected=mask[pi[:,None],addresses]
            magnitude=np.abs(selected);phase=np.angle(selected)
            if s.weight_bits:
                levels=2**s.weight_bits
                unit=np.maximum(magnitude.max(axis=1,keepdims=True),1e-30)/(levels-1)
                magnitude=np.rint(magnitude/unit)*unit
                phase=np.rint(phase*levels/(2*np.pi))*(2*np.pi/levels)
            writing=np.random.default_rng(seed+907031+1327*r)
            magnitude*=np.maximum(0.,1+writing.normal(0.,s.weight_amplitude_rms,magnitude.shape))
            phase+=writing.normal(0.,s.weight_phase_rms,phase.shape)
            actual=magnitude*np.exp(1j*phase)
            programming_error=max(programming_error,float(np.linalg.norm(actual-selected)/max(np.linalg.norm(selected),1e-30)))
            mask[pi[:,None],addresses]=actual
            pp=pump(mask)
        if noise:
            _,_,covariance=adjoint(op,pp,receive,loss_noise=True)
            spontaneous+=covariance[:,0,0].real/B
        programmed[r]=pp
        receive=di*(hand*mode_through)
    if s.qpm_error:op.qpm=op.qpm+s.qpm_error
    rng=np.random.default_rng(seed)
    idler=np.zeros((calls,npath,M),complex)
    brightness=np.sqrt(s.brightness*E_PH)
    ext=np.zeros((calls,R,M),complex)
    ext[...,:3*fs]=input_waves
    ext*=np.exp(-2j*np.pi*(F//2)*u)
    sig=to_spectrum(ext)*brightness*scale[None,:,None]
    ops=[]
    for lane in range(run):
        bank=copy(op);bank.qpm=op.qpm[lane::run]
        bank.phase_out=[a[lane::run] if a.ndim==2 else a for a in op.phase_out]
        ops.append(bank)
    backaction=0.
    residual=np.zeros((calls,R,3*fs),complex) if s.collect_signal else None
    c=s.coupling;ret=10**(-s.return_db/20)
    if s.pump_gdd:
        omega=2*np.pi*((np.fft.fftfreq(M)*fs+1)*pitch-centers[:,None])
        ret=ret*np.exp(.5j*s.pump_gdd*omega**2)
    pair=None
    if s.paired_pumps:
        from pump_pair import PumpPair
        pair=PumpPair(s,centers,fs,B,pitch)
    injection=(1-c*c)*(pair.through**2 if pair else 1.)
    cold=hot=peak=loss_num=loss_den=drift=0.
    merged=np.zeros_like(idler) if groups>1 else None
    for r in range(R):
        if groups>1 and r%depth==0:idler.fill(0.)
        base=programmed[r]
        free0=base*np.exp(-op.loss[2]*s.length)
        nominal=ret*free0
        feed=base-c*(pair.returned(nominal) if pair else nominal)
        cold+=B*np.sum(abs(base)**2)/injection
        hot+=B*np.sum(abs(feed)**2)/injection
        current=base.copy()
        for call in range(calls):
            if call%s.reads==0:current=base.copy()
            peak=max(peak,float(np.max(abs(to_time(current))**2)/word))
            drift=max(drift,float(np.linalg.norm(current-base)/max(np.linalg.norm(base),1e-30)))
            # The reverse pass meters spontaneous photons in the receiving mode,
            # including the vacuum entering at each lossy signal interval.
            signal=np.broadcast_to(sig[call,r],(npath,M))
            id_in=idler[call]*hand if r else idler[call]
            jitter=np.exp(1j*rng.normal(0.,s.phase_rad,(npath,1))) if noise else 1.
            if run==1:
                outgoing,value,returned=op.run(signal[None],id_in[None],(current*jitter)[None])
                if s.conjugate_output:
                    outgoing,value=separate(outgoing,value,mode_cross[r])
                idler[call]=value[0];returned=returned[0]
            else:
                travelling=signal[::run]
                returned=np.empty_like(current)
                incident_pump=current*jitter
                for level_index,bank in enumerate(ops):
                    sl=slice(level_index,None,run)
                    res,value,pump_out=bank.run(travelling[None],id_in[sl][None],incident_pump[sl][None])
                    if s.conjugate_output:
                        res,value=separate(res,value,mode_cross[r,sl])
                    idler[call,sl]=value[0];returned[sl]=pump_out[0]
                    if level_index+1<run:
                        free=travelling*np.exp(-al*s.length)*np.exp(1j*op.kprime[0]*s.length)*bank.phase_out[0]
                        backaction=max(backaction,float(np.linalg.norm(res[0]-free)/max(np.linalg.norm(free),1e-30)))
                        travelling=res[0]*signal_link
                outgoing=res
            if s.collect_signal:
                low=to_time(outgoing[0].sum(axis=0))[:3*fs]
                residual[call,r]=low*np.exp(2j*np.pi*(F//2)*u[:3*fs])/brightness
            loss_num+=np.sum(abs(current)**2)*np.exp(-2*op.loss[2]*s.length)-np.sum(abs(returned)**2)
            loss_den+=np.sum(abs(current)**2)*np.exp(-2*op.loss[2]*s.length)
            loop_phase=np.exp(1j*rng.normal(0.,s.return_phase,(npath,1))) if noise and s.return_phase else 1.
            stored=ret*returned*loop_phase/jitter
            current=feed+c*(pair.returned(stored,rng if noise else None) if pair else stored)
        if groups>1 and r%depth==depth-1:merged+=idler*merge
    if groups>1:
        idler=merged
        spontaneous*=merge**2
    # The full finite FIR passes out-of-band leakage and adjacent rows. Capture
    # every physical residue, including the incorrect branch at each time step.
    half=s.words//2
    long_indices=read0+np.arange(-half*fs,(half+1)*fs)
    valid=(long_indices>=0)&(long_indices<M)
    longt=(long_indices-read0)/fs
    traces=np.zeros((fold,calls,s.words*fs),complex)
    wave=to_time(idler)*aligned[None,:,None]/brightness
    for receive_offset in range(fold):
        k=carriers+order*(receive_offset-offset)
        center=np.exp(-2j*np.pi*(k[:,None]-F//2)*u)
        filtered=to_time(to_spectrum(wave*center)*fir)[...,np.clip(long_indices,0,M-1)]
        filtered*=valid
        traces[receive_offset]=np.sum(filtered*np.exp(2j*np.pi*k[:,None]*longt),axis=1)
    return traces,dict(cold_pj=cold,hot_pj=hot,peak_w=peak,depletion_fraction=loss_num/max(loss_den,1e-30),
                       return_field_drift=drift,calibration_relative_error=fit_error,programming_relative_error=programming_error,
                       spontaneous_photons=spontaneous*aligned**2,signal_backaction=backaction,residual_signal=residual)
