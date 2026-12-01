"""Finite-word optical row reassembly in the native signed optical comb code.

An anchor collector uses one programmed carrier residue and a timed phase
ramp to populate the remaining residues. Natural row pumping emits the chosen
residue directly; a passive sorter per bus also collects its unwanted beats.
In both circuits static branch delays and one shared combiner precede the
destination demux. Three-word arrays use the archived optical envelope gauge.
"""
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE.parent
DOT = ARCHIVE / "eight-rail-dot-1h"
sys.path.insert(0, str(DOT))
from gates import field_trace

T_PS = 1000. / 24.
C_MM_PS = 0.299792458
GROUP_INDEX = 2.2
RAILS = 8
MACS = 1024**2


def natural_collector_geometry(fold, buses, hold=2., taps_per_word=256):
    """Occupied passive hardware replacing the archived single row collector.

    Sort the R residues locally, then collect buses independently in R short
    row FIRs. An integer word hold commutes through all R collectors. For a
    fractional hold its repetition counts depend on the sorter delay arm and
    are implemented before the R-port Fourier transform in every bus instead.
    Downstream deskew and final wavelength interleaving are in output_cost().
    """
    R=fold
    M=taps_per_word
    repetitions=round(R*hold)
    if R not in (2,4) or M%R or not np.isclose(repetitions,R*hold) or hold<1:
        raise ValueError("The natural collector needs an integer number of T/R aperture intervals.")
    depth=int(np.log2(R))
    branch_taps=M//R
    if 2**int(np.log2(branch_taps))!=branch_taps or buses<1 or buses>branch_taps:
        raise ValueError("Unsupported pass count, number of populated buses, or tap density.")
    groups=np.minimum(2**np.arange(int(np.log2(branch_taps))),buses)
    inner_nodes=R*int(sum(groups))
    inner_delay=float(sum(groups/(2.**np.arange(1,len(groups)+1))))
    counts=[len(range(a,repetitions,R)) for a in range(R)]
    equal_repeats=all(q==counts[0] for q in counts)
    if equal_repeats:
        sort_couplers=2*(R-1)*buses
        sort_trims=(R-1)*buses
        sort_delay=buses*depth/2
        hold_couplers=2*R*(counts[0]-1)
        hold_delay=R*counts[0]*(counts[0]-1)/2
        hold_trims=R*(counts[0]-1)
    else:
        sort_couplers=(R-1+R*depth//2)*buses
        sort_trims=(R-1)*buses
        sort_delay=(R-1)/2*buses
        hold_couplers=2*sum(q-1 for q in counts)*buses
        hold_delay=sum(q*(q-1)/2 for q in counts)*buses
        hold_trims=sum(q-1 for q in counts)*buses
    count=2*inner_nodes+sort_couplers+hold_couplers
    trim=inner_nodes+sort_trims+hold_trims
    length=(inner_delay+sort_delay+hold_delay)*T_PS*C_MM_PS/GROUP_INDEX
    return dict(row_collector_couplers=count,trim_sites=trim,differential_delay_mm=length,
        inner_collectors=R,short_collector_couplers=2*inner_nodes,local_sorters=buses,
        local_sorter_couplers=sort_couplers,sorter_delay_mm=sort_delay*T_PS*C_MM_PS/GROUP_INDEX,
        hold_couplers=hold_couplers,hold_delay_mm=hold_delay*T_PS*C_MM_PS/GROUP_INDEX,
        hold_placement='one per collected residue' if equal_repeats else 'inside every physical bus sorter',
        hold_repetitions=counts,aperture_normalization_db=float(20*np.log10(
            np.sqrt(R*np.dot(counts,counts))/repetitions)),
        worst_coupler_depth=2*int(np.log2(M))+2*int(np.ceil(np.log2(max(counts)))),
        area_mm2_dense=count*.0012+trim*.001+length*.010,
        area_mm2_component=count*(.60/7)+trim*.06+length*.020)


@dataclass(frozen=True)
class OutputSettings:
    fold: int = 2
    mode: str = "interleaver"       # interleaver or normalized power star
    router: str = "mzi"             # mzi, spectral after shifting, or natural row pumping
    shifter: str = "ramp"           # voltage-limited ramp, or ideal control
    anchor_offset: int = 0          # fixed carrier index in each R-tooth group
    slot_ps: float = 180.
    offset_stride: int = 1          # destinations scheduled within each residue burst
    issue_ns: float = 6.7
    electrode_mm: float = 9.
    ramp_width_words: float = 2.25
    reset_ps: float = 12.
    router_length_mm: float = 4.5
    router_width_words: float = 2.35
    router_db_per_stage: float = .15
    destination_mm: float = 0.     # 1:8 demux electrode; default uses native shutter length
    destination_width_ps: float = 0.  # default is one native period + 12 ps
    destination_guide_db_cm: float = .5  # excess active-guide propagation per added cm
    coupler_db: float = .04
    delay_db_cm: float = .036
    phase_guide_db_cm: float = .5
    phase_access_db: float = .10
    shift_efficiency: float = 1.     # additional broadband coupling/transmission
    force_ramp_sections: int = 0    # zero chooses a count for voltage headroom
    timing_error_fs: float = 0.     # deterministic per-arm group delay sensitivity
    phase_error_rad: float = 0.     # deterministic phase sensitivity
    interleaver_edge: float = 1.    # relative tap on outer delays
    def __post_init__(self):
        if self.fold not in (1,2,4) or self.mode not in ('interleaver','star'):
            raise ValueError("Use one, two or four passes and a physical collector.")
        if self.router not in ('mzi','spectral','natural'):
            raise ValueError("Unknown subslot routing network.")
        if self.shifter not in ('ramp','ideal'):
            raise ValueError("Unknown frequency shifter.")
        if not 0 <= self.anchor_offset < self.fold:
            raise ValueError("Anchor must belong to the output tooth group.")
        if self.offset_stride not in (1,2,4,RAILS) or not 0<=self.interleaver_edge<=1:
            raise ValueError("Use a power-of-two rail burst and a passive aperture taper.")
        if not 0 < self.shift_efficiency <= 1 or self.slot_ps <= 0:
            raise ValueError("Invalid shift efficiency or slot period.")
        if min(self.destination_mm,self.destination_width_ps,self.destination_guide_db_cm)<0:
            raise ValueError("Destination lengths, width and loss must be nonnegative.")


def _center(s):
    span_words = (s.fold-1)/s.fold * (int(s.mode=='interleaver') + int(s.router=='spectral'))
    return .5 - span_words/2


def _ramp_sections(offset, s):
    if not offset and s.router!='spectral':
        return 0
    if s.force_ramp_sections:
        return s.force_ramp_sections
    maximum = max(s.anchor_offset,s.fold-1-s.anchor_offset) if s.router=='spectral' else abs(offset)
    return max(1, int(np.ceil(maximum*s.ramp_width_words*23./(s.electrode_mm*7.1))))


@lru_cache(maxsize=128)
def _line_transfer(mm):
    # Same 50-ohm traveling-wave platform as the archived optical shutter.
    # DC normalization: Vpi*L = 23 V mm. The chosen optical and RF group
    # indices and the RF source bandwidth retain propagation and dispersion.
    dt=.125
    ns=4096
    f=np.fft.rfftfreq(ns,dt)
    ghz=1000*f
    z=(np.arange(32)+.5)*mm/32
    loss=(.26*(1+1j)*np.sqrt(ghz)+.008*ghz)*np.log(10)/200
    transfer=mm/23.*np.exp(-loss[:,None]*z-
        2j*np.pi*f[:,None]*(2.23-2.20)*(z-mm/2)/C_MM_PS).mean(axis=1)/(1+1j*ghz/110.)
    return (np.arange(ns)-ns/2)*dt,transfer


@lru_cache(maxsize=256)
def _ramp(offset, s):
    """Finite unwrapped pulse: phase slope, then return voltage to zero in dark time."""
    time,transfer=_line_transfer(s.electrode_mm)
    n=_ramp_sections(offset,s)
    half=s.ramp_width_words*T_PS/2
    target=(2.*offset/T_PS)*np.clip(time,-half,half)*np.clip(
        1.-np.maximum(abs(time)-half,0.)/s.reset_ps,0.,1.)/n
    inverse=transfer.conj()/(abs(transfer)**2+(.024*s.electrode_mm/23.)**2)
    unconstrained=np.fft.irfft(np.fft.rfft(target)*inverse,n=len(time))
    drive=np.clip(unconstrained,-8.,8.)
    phase_pi=n*np.fft.irfft(transfer*np.fft.rfft(drive),n=len(time))
    energy_pj=float(n*np.sum(drive**2)*.125/50/.65)
    support=abs(time)<=half-3.
    err=np.pi*(phase_pi-(2.*offset/T_PS)*time)
    return time,phase_pi,dict(sections=n,drive_pj_per_firing=energy_pj,
        max_source_voltage=float(np.max(abs(drive))),unclipped_peak_v=float(np.max(abs(unconstrained))),
        core_rms_phase_error_rad=float(np.sqrt(np.mean(err[support]**2))))


def _route_trace(s):
    width=s.router_width_words*T_PS
    return field_trace(s.router_length_mm,width,group=1)


def _fixed_transmission(o, s):
    depth=int(np.log2(s.fold))
    ds=(s.fold-1-o)*s.slot_ps*s.offset_stride*C_MM_PS/GROUP_INDEX
    router_loss={'mzi':s.router_db_per_stage,'spectral':2*s.coupler_db,'natural':0.}
    db = depth*router_loss[s.router]+ds*s.delay_db_cm/10
    # A radix-2 Fourier interleaver uses one MZI (two couplers) per binary
    # stage on a path. A uniform passive star can be built using one coupler
    # per binary stage. Excess loss and ideal port selection are distinct.
    db += depth*(2 if s.mode=='interleaver' else 1)*s.coupler_db
    shift=o-s.anchor_offset
    if s.router!='natural' and (shift or s.router=='spectral'):
        db += s.phase_access_db+_ramp_sections(shift,s)*s.electrode_mm*s.phase_guide_db_cm/10
    field=10**(-db/20)
    if shift and s.router!='natural': field*=np.sqrt(s.shift_efficiency)
    return field


def output_preemphasis(settings):
    s=settings
    star=np.sqrt(s.fold) if s.mode=='star' else 1.
    tap_gain=_taps(s.fold,s.interleaver_edge).sum() if s.mode=='interleaver' else 1.
    return np.array([star/(tap_gain*_fixed_transmission(o,s)) for o in range(s.fold)])


@lru_cache(maxsize=48)
def _taps(R,edge):
    # Balanced initial unitary DFT and one adjustable final combiner.
    # Squared receive coefficients sum to 1/R at every frequency.
    if R==1: return np.array([1.])
    weights=np.array([1.,edge]) if R==2 else np.array([edge,1.,1.,edge])
    return weights/(np.linalg.norm(weights)*np.sqrt(R))


def _delayed(x,samples):
    if samples==0:
        return x
    y=np.zeros_like(x)
    y[...,samples:]=x[...,:-samples]
    return y


def _shift_samples(x,delta):
    """Linear time translation with zero exterior; fractional part is bandlimited."""
    whole=int(np.rint(delta))
    if abs(whole)>=x.shape[-1]:
        return np.zeros_like(x)
    rest=delta-whole
    src=x
    if abs(rest)>1e-10:
        n=x.shape[-1]
        extended=np.pad(x,[(0,0)]*(x.ndim-1)+[(n//2,n-n//2)])
        phase=np.exp(-2j*np.pi*np.fft.fftfreq(2*n)*rest)
        src=np.fft.ifft(np.fft.fft(extended,axis=-1)*phase,axis=-1)[...,n//2:n//2+n]
    if whole >= 0:
        return _delayed(src,whole)
    result=np.zeros_like(src)
    result[...,:whole]=src[...,-whole:]
    return result


def _interleave(wave,o,s,fs,input_sorter=False):
    out=np.zeros_like(wave,dtype=complex)
    taps=_taps(s.fold,1. if input_sorter else s.interleaver_edge)
    for arm in range(s.fold):
        delay=arm*fs//s.fold
        # Deviations are differential expectations after common reference
        # removal. Calibrate carrier phase at the center of the native band.
        coord=0. if s.fold==1 else (2*arm/(s.fold-1)-1)
        err_ps=coord*s.timing_error_fs/1000
        phase=2*np.pi*o*arm/s.fold+coord*s.phase_error_rad+2*np.pi*65.5*err_ps/T_PS
        transmission=10**(-(delay/fs*T_PS*C_MM_PS/GROUP_INDEX*s.delay_db_cm/10)/20)
        delayed=(_shift_samples(wave,delay+err_ps*fs/T_PS) if err_ps else _delayed(wave,delay))
        out+=np.exp(1j*phase)*transmission*delayed*taps[arm]
    return out


def _translated(raw, o, t, s):
    shift=o-s.anchor_offset
    center=_center(s)
    if shift and s.shifter=='ramp':
        ramp_t,phase_pi,_=_ramp(shift,s)
        phase=np.pi*np.interp((t-center)*T_PS,ramp_t,phase_pi,left=0,right=0)+2*np.pi*shift*center
    else:
        phase=2*np.pi*shift*t
    return raw*np.exp(1j*phase)


def reassemble_destinations(records, settings):
    """All destinations together, including tails reappearing in neighboring slots.

    records is (destinations,R,...,3*fs). The first and last destination in
    this vector have blank neighboring vectors here. The extra disjoint dark
    interval is checked separately for steady continuous calls.
    """
    s=settings
    x=np.asarray(records)
    if x.ndim<3 or x.shape[1]!=s.fold or x.shape[-1]%3:
        raise ValueError("Expected destinations × subslots × ... × three-word records.")
    fs=x.shape[-1]//3
    if fs%s.fold:
        raise ValueError("The sample rate must resolve all delays.")
    n_dest=x.shape[0]
    nd=np.arange(n_dest)
    base=(nd//s.offset_stride)*s.offset_stride*s.fold+nd%s.offset_stride
    if s.fold==1:
        return x[:,0].copy()
    if s.router=='natural' and (x.ndim<4 or x.shape[2]!=s.fold):
        raise ValueError("A natural pump requires one physical record per receiving residue for every subslot.")
    # Give rejected packets physical tails beyond the archival 3T output window.
    pad=2*fs
    t=(np.arange(3*fs+2*pad)-pad)/fs-1
    clock=(t-_center(s))*T_PS
    if s.router=='mzi':
        times,trace,_=_route_trace(s)
        cross=np.interp(clock,times,trace[0],left=0.,right=0.)
        # 40 dB static extinction; enforce a lossless per-junction division.
        cross=np.clip(cross,-1.,1.)*np.sqrt(1.-1e-4)
        bar=np.sqrt(np.maximum(0.,1-cross**2))
    template=x[:,0,0] if s.router=='natural' else x[:,0]
    out=np.zeros_like(template,dtype=complex)
    for o in range(s.fold):
        raw=np.pad(x[:,o],[(0,0)]*(x[:,o].ndim-1)+[(pad,pad)])
        for a in range(s.fold):
            if s.router=='natural':
                # Row FIR/readout is already the product of reception on
                # residue a, the truncated M/R collector, and the H-word hold.
                # Each scheduled slot carries all R (including spurious) fields.
                path=raw[:,a]*_fixed_transmission(a,s)
            elif s.router=='spectral':
                # All offsets traverse the common phase electrode, then the
                # correct/wrong residue in the actual passive demultiplexer.
                path=_interleave(_translated(raw,o,t,s),a,s,fs,input_sorter=True)
                # The variable post-sorter loss is the alignment delay on a.
                path*=(_fixed_transmission(o,s)*10**(-(o-a)*s.slot_ps*s.offset_stride*C_MM_PS/
                    GROUP_INDEX*s.delay_db_cm/10/20))
            else:
                power=np.ones_like(t)
                for bit in range(int(np.log2(s.fold))-1,-1,-1):
                    active=(a>>(bit+1)==o>>(bit+1)) and bool((o>>bit)&1)
                    if (a>>bit)&1:
                        power*=cross if active else .01
                    else:
                        power*=bar if active else np.sqrt(1.-1e-4)
                # Fixed path a always has its own feed loss. Unwanted packets
                # that reach that path see its ramp timing; current upper bound
                # on leakage also holds if their detailed phase differs.
                path=_translated(raw*power,a,t,s)*_fixed_transmission(a,s)
            if s.mode=='interleaver':
                path=_interleave(path,a,s,fs)
            else:
                path=path/np.sqrt(s.fold)
            destinations=np.subtract.outer(base,base)+(o-a)*s.offset_stride
            for slots in np.unique(destinations):
                dt=slots*s.slot_ps*fs/T_PS
                if abs(dt)>=path.shape[-1]:
                    continue
                field=_shift_samples(path,dt)[...,pad:pad+3*fs]
                src,dst=np.where(destinations==slots)
                out[dst]+=field[src]
    return out


def reassemble(records, settings):
    """Map sparse (subslot,...,three words) antenna fields to one ungated record.

    Timestamp 0 is the START of the middle word. Each incoming mask and the
    phase ramp have already been registered to this local reference, as in the
    archived exit_record. Equal fixed branch timing is assumed for the
    (R-1-o)*slot_ps delays; their differential optical losses are applied.
    The added causal interleaver delays are applied to complex waveforms in
    samples. Recommended release_start=T*(hold/2 + (R-1)/(2R)) in this mode.
    The phase on an undesired sideband also propagates through the filters.
    """
    s=settings
    x=np.asarray(records)
    if len(x)!=s.fold or x.shape[-1]%3:
        raise ValueError("Need one complete three-word record per residue.")
    fs=x.shape[-1]//3
    if fs%s.fold:
        raise ValueError("Sample rate must resolve T/R arm differences.")
    if s.fold==1:
        return x[0].copy()
    if s.router in ('spectral','natural'):
        return reassemble_destinations(x[None],s)[0]
    t=np.arange(3*fs)/fs-1.
    center=_center(s)
    clock=(t-center)*T_PS
    rt,rf,_=_route_trace(s)
    cross=np.interp(clock,rt,rf[0],left=0.,right=0.)
    total=np.zeros_like(x[0],dtype=complex)
    for o, raw in enumerate(x):
        # Assume nominal off-state transfer on selected bar paths. Cross
        # transients are propagated; rejected windows require separate guard tests.
        accepted=cross**o.bit_count()
        mapped=_translated(raw*accepted,o,t,s)*_fixed_transmission(o,s)
        if s.mode=='star':
            total+=mapped/np.sqrt(s.fold)
            continue
        total+=_interleave(mapped,o,s,fs)
    return total


def output_cost(settings):
    """Incremental shared bank only, excluding original destination demux/shutter."""
    s=settings
    R=s.fold
    if R==1:
        return dict(rf_fj_mac=0.,area_mm2_dense=0.,area_mm2_component=0.,
                    switch_sites=0,phase_sections=0,passive_couplers=0)
    levels=int(np.log2(R))
    cross_events=RAILS*sum(o.bit_count() for o in range(R))
    routing_pj=cross_events*_route_trace(s)[2]['wall_pj'] if s.router=='mzi' else 0.
    shift_records=[dict(signed_shift=o-s.anchor_offset,**_ramp(o-s.anchor_offset,s)[2])
                   for o in range(R) if o!=s.anchor_offset and s.router!='natural']
    shift_pj=RAILS*sum(r['drive_pj_per_firing'] for r in shift_records)
    physical_shift_sections=(max(r['sections'] for r in shift_records)
        if s.router=='spectral' else sum(r['sections'] for r in shift_records))
    if s.shifter=='ideal':
        shift_pj=0. # explicit optical ideal-control only
    deskew_mm=R*(R-1)/2*s.slot_ps*s.offset_stride*C_MM_PS/GROUP_INDEX
    # Realizable interleaver binary tree: R/2 first-stage 2:1 devices with
    # T/R delay, R/4 next-level devices with 2T/R delay, ..., etc. Four
    # arms require three MZIs and total differential length (log2 R)*T/2.
    interleave_mm=levels/2*T_PS*C_MM_PS/GROUP_INDEX*(
        int(s.mode=='interleaver')+int(s.router=='spectral'))
    couplers=(2 if s.mode=='interleaver' else 1)*(R-1)
    if s.router=='spectral':
        couplers+=2*(R-1)
    if s.interleaver_edge!=1 and R==4 and s.mode=='interleaver':
        # General 4-point DFT + four weighted coherent inputs uses seven
        # couplers, with 0,1,2,3 quarters of a word in separate arms.
        couplers+=1
        interleave_mm+=.5*T_PS*C_MM_PS/GROUP_INDEX
    switch_sites=R-1 if s.router=='mzi' else 0
    sites=[(switch_sites*s.router_length_mm+physical_shift_sections*s.electrode_mm)*w
           +(deskew_mm+interleave_mm)*pitch +couplers*site for w,pitch,site in
           ((.11,.010,.0012),(.25,.020,.60/7))]
    return dict(rf_fj_mac=(routing_pj+shift_pj)*1000/MACS,
        router_fj_mac=routing_pj*1000/MACS,shifter_fj_mac=shift_pj*1000/MACS,
        switch_sites=switch_sites,shift_paths={'mzi':R-1,'spectral':1,'natural':0}[s.router],phase_sections=physical_shift_sections,
        switch_cross_events_per_vector=cross_events if s.router=='mzi' else 0,shifter_firings_per_vector=RAILS*(R-1) if shift_records else 0,
        passive_couplers=couplers,deskew_delay_mm=deskew_mm,interleaver_delay_mm=interleave_mm,
        area_mm2_dense=sites[0],area_mm2_component=sites[1],
        fixed_power_loss_db_by_subslot=(20*np.log10(output_preemphasis(s))).tolist(),
        shifter_drive=shift_records,projected_shifter=s.shifter=='ramp' and s.router!='natural')
