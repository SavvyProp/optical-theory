"""Propagate complete row packets through every dispersive output delay and MZI."""
from dataclasses import asdict,dataclass
import numpy as np
from scipy import fft
from output_clock import periodic_network
from output_optics import (C_MM_PS,GROUP_INDEX,RAILS,T_PS,_fixed_transmission,
                          _interleave,_shift_samples)


@dataclass(frozen=True)
class OutputDispersion:
    chip_beta2_ps2_km: float = -13.
    fiber_beta2_ps2_km: float = -21.7
    precompensate: bool = True
    differential_phase_rad: float = 0.  # signed end-to-end, after calibration
    differential_timing_fs: float = 0.  # endpoint relative to shortest path


def geometry(s,schedule,card):
    c=card if isinstance(card,OutputDispersion) else OutputDispersion(**card)
    # No external fiber on residue alignment arms. The first fiber_levels
    # shared destination levels use two external ports per delayed branch.
    residue=(s.fold-1-np.arange(s.fold))*s.offset_stride*s.slot_ps
    levels=np.asarray(schedule['delay_steps_by_level'])*s.slot_ps
    fiber=np.arange(3)<schedule.get('fiber_levels',0)
    residue_gdd=residue*C_MM_PS/GROUP_INDEX*c.chip_beta2_ps2_km*1e-6
    level_gdd=levels*C_MM_PS*np.where(fiber,c.fiber_beta2_ps2_km/1.468,
                                     c.chip_beta2_ps2_km/GROUP_INDEX)*1e-6
    early=(np.arange(RAILS)[:,None]&np.array([4,2,1]))==0
    return c,residue,levels,residue_gdd,level_gdd,early


def output_premask(settings,schedule,card):
    """One static complex pre-rotation per (destination,offset,native output q)."""
    c,_,_,residue_gdd,level_gdd,early=geometry(settings,schedule,card)
    gdd=(early@level_gdd)[:,None]+residue_gdd[None,:]
    omega=2*np.pi*(np.arange(132)-65.5)/T_PS
    return np.exp(-.5j*gdd[...,None]*omega**2*int(c.precompensate))


def _propagate(wave,fs,gdd,timing_fs=0.,phase_rad=0.):
    if gdd==0. and timing_fs==0.:
        return wave*np.exp(1j*phase_rad) if phase_rad else wave
    omega=2*np.pi*(fft.fftfreq(wave.shape[-1],T_PS/fs)-65.5/T_PS)
    transfer=np.exp(1j*(.5*gdd*omega**2-omega*timing_fs/1000.+phase_rad))
    return fft.ifft(fft.fft(wave,axis=-1)*transfer,axis=-1)


def native_output_fabric(records,settings,fs,issue_ps,gate_mm,schedule,card,
                      applied_destination_loss_db=None,shutter_width=T_PS,
                      shutter_shift=0.,floor_db=40.):
    """Gated optical fields (8,calls,3*fs) and RF/material diagnostics.

    Source records are (8,R,R,calls,odd_words*fs), centered on each locally
    clocked native word. Delay is represented by translating the time origin.
    Dispersion remains inside the correct sequence of physical switches.
    """
    s=settings
    R=s.fold
    x=np.asarray(records)
    if s.router!='natural' or x.ndim!=5 or x.shape[:3]!=(RAILS,R,R) or x.shape[-1]%fs:
        raise ValueError("Requires natural carrier records from all pumped and received residues.")
    calls=x.shape[-2]
    words=x.shape[-1]//fs
    if words<3 or not words%2 or issue_ps+.01<8*R*s.slot_ps or fs%R:
        raise ValueError("Invalid native pulse, sampling rate, or overlapping input issue interval.")
    c,residue_ps,levels,residue_gdd,level_gdd,early=geometry(s,schedule,card)
    target_loss=np.asarray(schedule['destination_loss_db'])
    applied=np.asarray(target_loss if applied_destination_loss_db is None else applied_destination_loss_db)
    # Destination 7 has no alignment delays. In 3,5,6 exactly one is used.
    level_loss=target_loss[[3,5,6]]-target_loss[7]
    total_delay=float(residue_ps.max()+levels.sum())
    dt=T_PS/fs
    train=np.asarray(schedule['slot_index'])
    arrival=train[:,:,None]+(R-1-np.arange(R))[None,None,:]*s.offset_stride
    release=train[:,-1]
    # Include one independently populated vector on each side. The FFT has a
    # further >5T blank guard at each end for the dispersive impulse response.
    guard=6*fs
    n=fft.next_fast_len(int(np.ceil(((calls+1)*issue_ps+arrival.max()*s.slot_ps)/dt))+2*guard+3*fs)
    mix=np.zeros(n,complex)
    for r in range(RAILS):
        uncharge=10.**(applied[r]/20.)
        for o in range(R):
            for a in range(R):
                # Added blank words prevent periodic wrap of GDD tails from
                # the archival finite-record crop. Common 0.97 dB row-filter
                # loss is already present before this section.
                p=2*fs
                wave=np.pad(x[r,o,a],((0,0),(p,p)))
                fraction=residue_ps[a]/max(1.,total_delay)
                path=_propagate(wave,fs,residue_gdd[a],fraction*c.differential_timing_fs,
                                fraction*c.differential_phase_rad)
                path=path*uncharge*_fixed_transmission(a,s)
                path=_interleave(path,a,s,fs) if s.mode=='interleaver' else path/np.sqrt(R)
                for v in range(-1,calls+1):
                    t=(v+1)*issue_ps+arrival[r,o,a]*s.slot_ps
                    pos=t/dt+guard-(words//2)*fs-p
                    index=int(np.rint(pos))
                    rest=pos-index
                    packet=path[v%calls]
                    if abs(rest)>1.e-10: packet=_shift_samples(packet,rest)
                    mix[index:index+len(packet)]+=packet
    t_ps=(np.arange(n)-guard)*dt
    clock,nodes,shutters,meter=periodic_network(s,issue_ps,gate_mm,shutter_width,
                                               shutter_shift,floor_db,physical_nodes=True)
    periodic=t_ps%issue_ps
    def drive(field):
        # Append the first sample at the periodic boundary so np.interp
        # does not extend the last index over a fractional sample interval.
        return np.interp(periodic,np.r_[clock,issue_ps],np.r_[field,field[0]])
    state=[mix]
    for level,bit in enumerate((2,1,0)):
        next_stage=[]
        for prefix,field in enumerate(state):
            bar,cross=nodes[bit,prefix]
            delayed=drive(bar)*field*10.**(-level_loss[level]/20.)
            fraction=levels[level]/max(1.,total_delay)
            next_stage.extend((_propagate(delayed,fs,level_gdd[level],fraction*c.differential_timing_fs,
                                          fraction*c.differential_phase_rad),field*drive(cross)))
        state=next_stage
    result=np.empty((RAILS,calls,3*fs),complex)
    for r,field in enumerate(state):
        gated=field*drive(shutters[r])
        for v in range(calls):
            start=((v+1)*issue_ps+release[r]*s.slot_ps)/dt+guard-fs
            index=int(np.rint(start))
            delta=start-index
            # Guard the sub-sample reference interpolation independently from
            # the physical neighboring packets already present on this line.
            window=gated[index-fs:index+4*fs]
            result[r,v]=(_shift_samples(window,-delta) if abs(delta)>1e-10 else window)[fs:4*fs]
    return result,dict(**meter,output_dispersion=asdict(c),source_record_words=words,
        residue_gdd_ps2=residue_gdd.tolist(),destination_gdd_ps2=(early@level_gdd).tolist(),
        maximum_absolute_packet_gdd_ps2=float(np.max(abs((early@level_gdd)[:,None]+residue_gdd[None,:]))),
        total_chronological_samples=n,independent_neighbor_vectors='circular reuse of all distinct supplied calls')
