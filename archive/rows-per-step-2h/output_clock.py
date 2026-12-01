"""Periodic finite-voltage clock for the 1:8 destination MZIs and native shutters."""
from functools import lru_cache
import numpy as np
from output_optics import RAILS, T_PS
from gates import field_trace


def destination_geometry(s,shutter_mm):
    mm=s.destination_mm or shutter_mm
    width=s.destination_width_ps or (T_PS+12.)
    difference=mm-shutter_mm
    return dict(physical_destination_mzis=7,destination_electrode_mm=mm,
        destination_pulse_ps=width,terminal_shutter_electrode_mm=shutter_mm,
        destination_added_active_guide_db_per_path=3*difference*s.destination_guide_db_cm/10.,
        destination_area_delta_dense_mm2=7*difference*.11,
        destination_area_delta_component_mm2=7*difference*.25)


def line_response(mm,f):
    ghz=1000*f
    z=(np.arange(32)+.5)*mm/32
    losses=(.26*(1+1j)*np.sqrt(ghz)+.008*ghz)*np.log(10)/200
    return mm/23.*np.mean(np.exp(-losses[:,None]*z-
        2j*np.pi*f[:,None]*.03*(z-mm/2)/.299792458),axis=1)/(1+1j*ghz/110.)


@lru_cache(maxsize=8)
def single_drive(mm,width):
    dt=.125
    n=2048
    t=(np.arange(n)-n/2)*dt
    H=line_response(mm,np.fft.rfftfreq(n,dt))
    target=np.clip((width/2-abs(t))/4.5+.5,0,1)
    source=np.clip(np.fft.irfft(np.fft.rfft(target)*H.conj()/(abs(H)**2+(.024*mm/23.)**2)),
                   -8.,8.)
    clock,field,meter=field_trace(mm,width,1)
    swing=np.fft.irfft(np.fft.rfft(source)*H)
    np.testing.assert_allclose(np.sin(.5*np.pi*swing),field[0],atol=4e-13)
    np.testing.assert_allclose(np.sum(source**2)*dt/50/.65,meter['wall_pj'],rtol=1e-10)
    return clock,source,meter['wall_pj']


@lru_cache(maxsize=8)
def period_transfer(mm,period):
    n=round(period/.125)
    return line_response(mm,np.fft.rfftfreq(n,period/n))


@lru_cache(maxsize=12)
def periodic_network(s,period_ps,mm,shutter_width=T_PS,shutter_shift=0.,floor_db=40.,physical_nodes=False):
    """RF on every physical tree node; all copies share the same issue clock.

    Each node is referred to the input of the destination demux. Reaching
    the node adds a fixed prefix delay to both its optical and electrical
    timing. Reaching the final leaf adds the corresponding fixed route delay
    to its shutter as well, so these delays cancel in the per-leaf aperture.
    """
    G=s.offset_stride
    d=np.arange(RAILS)
    base=(d//G)*G*s.fold+d%G
    centers=(base+(s.fold-1)*G)*s.slot_ps + T_PS/2
    n=round(period_ps/.125)
    dt=period_ps/n
    t=np.arange(n)*dt
    geometry=destination_geometry(s,mm)
    route_mm=geometry['destination_electrode_mm']
    route_width=geometry['destination_pulse_ps']
    H=period_transfer(route_mm,period_ps)
    phase_masks=np.ones((RAILS,n),complex)
    clock,drive,single=single_drive(route_mm,route_width)
    archived=single_drive(mm,T_PS+12.)[2]
    total=0.
    peak=0.
    clipping=0.
    node={}
    for bit in (2,1,0):
        for prefix in range(2**(2-bit)):
            leaves=np.flatnonzero((d>>(bit+1))==prefix)
            events=centers[leaves[(d[leaves]>>bit)&1==1]]
            command=np.zeros(n)
            for center in events:
                w=int(np.ceil((clock[-1]-clock[0])/dt))+3
                ix=np.arange(w)+int(np.floor((center+clock[0])/dt))
                command[ix%n]+=np.interp(ix*dt-center,clock,drive,left=0,right=0.)
            peak=max(peak,abs(command).max())
            cmd=np.clip(command,-8.,8.)
            clipping=max(clipping,abs(command-cmd).max())
            total+=np.vdot(cmd,cmd).real*dt/50/.65
            swing=np.fft.irfft(np.fft.rfft(cmd)*H,n=n)
            cross=np.sin(np.pi*swing/2)
            bar=np.cos(np.pi*swing/2)
            # A static quadrature arm imbalance sets 40 dB extinction.
            cx=np.sqrt(1-1e-4)*cross + .01j*bar
            rx=np.sqrt(1-1e-4)*bar + .01j*cross
            if physical_nodes: node[bit,prefix]=(rx,cx)
            for r in leaves:
                phase_masks[r]*=cx if (r>>bit)&1 else rx
    unitary_error=np.max(abs(np.sum(abs(phase_masks)**2,axis=0)-1))
    shutter_clock,shutters,_=field_trace(mm,shutter_width,2)
    whole=[]
    ends=[]
    eps=10.**(-floor_db/20.)
    for r in range(RAILS):
        local=(t-centers[r]-shutter_shift+period_ps/2)%period_ps-period_ps/2
        u=np.interp(local,shutter_clock,shutters[r%2],left=0.,right=0.)
        ends.append(np.sqrt(1-eps**2)*u+1j*eps*np.sqrt(np.maximum(0.,1.-u*u)))
        whole.append(phase_masks[r]*ends[-1])
    meter=dict(**geometry,
        demux_periodic_wall_pj=float(total),demux_isolated_wall_pj=12*single,
        archived_demux_isolated_wall_pj=12*archived,
        periodic_demux_rf_change_fj_per_mac=float((total-12*archived)*1000/1024**2),
        periodic_vs_isolated_current_device_fj_per_mac=float((total-12*single)*1000/1024**2),
        unconstrained_peak_v=float(peak),voltage_clip_above_8v=float(clipping),
        passive_routing_power_error=float(unitary_error))
    return (t,node,np.array(ends),meter) if physical_nodes else (t,np.array(whole),meter)


def natural_output_ports(records,settings,fs,issue_ps,gate_mm,destination_loss_db=None,
                      shutter_width=T_PS,shutter_shift=0.,floor_db=40.):
    """All eight optical outputs after the 1:8 tree and native shutters.

    records is (destination, source residue, receiving residue, calls, L*fs)
    with L odd. Each call follows the preceding call by issue_ps. Replay the
    independent vectors as a repeating sequence to populate both boundaries.
    Each collected native word occupies the middle of the returned 3T record.
    """
    from output_optics import _fixed_transmission,_interleave,_shift_samples
    s=settings
    x=np.asarray(records)
    R=s.fold
    if x.ndim!=5 or x.shape[:3]!=(RAILS,R,R) or x.shape[-1]%fs or s.router!='natural':
        raise ValueError("Natural routing requires all R-by-R finite bus outputs per destination.")
    words=x.shape[-1]//fs
    if words<3 or not words%2 or fs%R or issue_ps+.01<RAILS*R*s.slot_ps:
        raise ValueError("Use a centered odd >=3-word record and allow all programmed input slots.")
    passive_loss=np.array(destination_loss_db if destination_loss_db is not None else np.zeros(RAILS))
    if passive_loss.shape!=(RAILS,):
        raise ValueError("Expected the per-intended-rail output timing loss already applied in the replay.")
    n_calls=x.shape[-2]
    output=np.zeros((RAILS,n_calls,3*fs),complex)
    foreign=np.zeros_like(output)
    other_call=np.zeros_like(output)
    G=s.offset_stride
    rix=np.arange(RAILS)
    base=(rix//G)*G*R+rix%G
    release=base+(R-1)*G
    half=words//2
    for r in rix:
        for o in range(R):
            for a in range(R):
                wave=np.pad(x[r,o,a],((0,0),(0,fs)))
                path=wave*_fixed_transmission(a,s)
                if s.mode=='interleaver':
                    path=_interleave(path,a,s,fs)
                else:
                    path/=np.sqrt(R)
                arrival=base[r]+(o+R-1-a)*G
                for dst in rix:
                    gap_ps=(arrival-release[dst])*s.slot_ps
                    # Only donor vector centers whose finite optical support
                    # crosses this 3T aperture can enter the encoded output.
                    extent=(half+4)*T_PS
                    first=int(np.ceil((-extent-gap_ps)/issue_ps))
                    last=int(np.floor((extent-gap_ps)/issue_ps))
                    for lag in range(first,last+1):
                        source_start=(half-1)*fs-(gap_ps+lag*issue_ps)/T_PS*fs
                        idx=int(np.rint(source_start))
                        left=max(0,-idx)
                        right=min(3*fs,len(path[0])-idx)
                        if left>=right: continue
                        fraction=source_start-idx
                        moved=_shift_samples(path,-fraction) if abs(fraction)>1.e-10 else path
                        piece=moved[:,idx+left:idx+right]
                        if lag: piece=np.roll(piece,-lag,axis=0)
                        # Archived per-job output loss belongs to r. Correct
                        # the actual route loss when an unintended port wins.
                        piece=piece*10.**((passive_loss[r]-passive_loss[dst])/20.)
                        output[dst,:,left:right]+=piece
                        if lag or r!=dst or o!=a:
                            foreign[dst,:,left:right]+=piece
                        if lag: other_call[dst,:,left:right]+=piece
    time,clock,meter=periodic_network(s,issue_ps,gate_mm,shutter_width,shutter_shift,floor_db)
    t=np.arange(3*fs)*T_PS/fs-T_PS
    gate=np.stack([np.interp(t+rel*s.slot_ps,time,h,period=issue_ps)
        for rel,h in zip(release,clock)])[:,None,:]
    output*=gate
    foreign*=gate
    other_call*=gate
    good=output-foreign
    native=slice(fs,2*fs)
    norm=max(1.e-30,np.linalg.norm(good[...,native]))
    power=np.sum(abs(good[...,native])**2,axis=(0,2))
    return output,dict(**meter,record_words=words,period_ps=issue_ps,
        foreign_field_rms_in_word=float(np.linalg.norm(foreign[...,native])/norm),
        foreign_field_rms_in_three_words=float(np.linalg.norm(foreign)/norm),
        other_vector_field_rms_in_word=float(np.linalg.norm(other_call[...,native])/norm),
        per_vector_foreign_in_word=np.sqrt(np.sum(abs(foreign[...,native])**2,axis=(0,2))/power).tolist())
