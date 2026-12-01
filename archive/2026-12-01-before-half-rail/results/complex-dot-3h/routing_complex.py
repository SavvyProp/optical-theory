"""Passive input replay, switch timing, optical insertions and occupied parts."""
from functools import lru_cache
from fractions import Fraction
import sys
import numpy as np
from guide_search import ARCHIVE,T
from complex_mvm import Port

sys.path.insert(0,str(ARCHIVE/'rows-per-step-2h'))
sys.path.insert(0,str(ARCHIVE/'2026-11-29-mvm-design-search/results/spatial-awgr-4h/parametric'))
from output_clock import field_trace,line_response,single_drive
from output_optics import natural_collector_geometry
sys.path.insert(0,str(ARCHIVE/'eight-rail-dot-1h/layout'))
from routing import CARDS

SPEED=.299792458/2.2


@lru_cache(maxsize=32)
def output_clock(rails,fold,slot_ps,issue_ps,gate_mm,width,tree_only=False,word=T):
    """RF into finite 50-ohm lines, optical field transfer on every leaf."""
    n=round(issue_ps/.125)
    dt=issue_ps/n
    t=np.arange(n)*dt
    centers=(np.arange(rails)*fold+fold-1)*slot_ps+word/2
    H=line_response(gate_mm,np.fft.rfftfreq(n,dt))
    clock,drive,_=single_drive(gate_mm,width+9.)
    total=0.
    fields=np.ones((rails,n),complex)
    for level in range(int(np.log2(rails))):
        bit=int(np.log2(rails))-1-level
        for prefix in range(2**level):
            leaves=np.flatnonzero(np.arange(rails)>>(bit+1)==prefix)
            cmd=np.zeros(n)
            for center in centers[leaves[(leaves>>bit)&1==1]]:
                i=np.arange(round(257/dt)+4)+int(np.floor((center+clock[0])/dt))
                np.add.at(cmd,i%n,np.interp(i*dt-center,clock,drive,left=0.,right=0.))
            cmd=np.clip(cmd,-8.,8.)
            total+=float(np.sum(cmd**2)*dt/50/.65)
            theta=np.pi/2*np.fft.irfft(np.fft.rfft(cmd)*H,n=n)
            c,s=np.cos(theta),np.sin(theta)
            for leaf in leaves:
                a,b=(s,c) if (leaf>>bit)&1 else (c,s)
                fields[leaf]*=np.sqrt(1-.01**2)*a+.01j*b
    if tree_only:return t,fields,total
    # Leaf clocks are paired after optical deskew and referred back to the tree.
    tc,shutters,receipt=field_trace(gate_mm,width,2)
    for r,center in enumerate(centers):
        rel=(t-center+issue_ps/2)%issue_ps-issue_ps/2
        u=np.interp(rel,tc,shutters[r%2],left=0.,right=0.)
        fields[r]*=np.sqrt(1-.01**2)*u+.01j*np.sqrt(np.maximum(0.,1-u*u))
    return t,fields,total+rails/2*receipt['wall_pj']


def timing(port,m,slot_words,min_issue_ns):
    T=port.word_ps
    slots=port.size//m
    slot=slot_words*T
    issue_words=max(slots*slot_words,int(np.ceil(min_issue_ns*1000/T-1e-9)))
    return slot,issue_words*T


def routing(port,m,length,slot_words=5,min_issue_ns=0.,gate_mm=9.,gate_width=44.,method='butterfly',hold=2.,allocation='low',front=True,out_length=4.,front_length=1.,signal_reuse=1,burst=4,read_tap=1.,loop_gain_db=0.,loop_gain_length=3.,partial_depth=0,front_groups=1,output_gain=True):
    """Hardware and actual per-path amplitude losses for equal brightness vectors."""
    T=port.word_ps
    a=CARDS[allocation]
    b=CARDS['low']  # footprint sensitivity does not silently change optical loss.
    R,D,N=port.rails,port.teeth,port.size
    S,fold=N//m,D//m
    copies=m//signal_reuse
    if copies*signal_reuse!=m:raise ValueError("Signal run must divide the row count.")
    if front_groups not in (1,2,4,8) or copies%front_groups:
        raise ValueError("Each spatial preamplifier needs complete rows of input fanout.")
    if front_groups>1 and (method!='butterfly' or not front):
        raise ValueError("Spatial preamplifiers feed individual passive replay trees.")
    if any(v&(v-1) for v in (R,D,m,S,fold)) or fold>8:
        raise ValueError('This physical output router implements folds 1, 2, 4 and 8.')
    slot,issue=timing(port,m,slot_words,min_issue_ns)
    if method=='return':
        # Both interferometer arms include the physical flight through the
        # matrix leg, its ports, the return selection switch and access routing.
        flight=(signal_reuse*length*2.437+gate_mm*2.23+(loop_gain_length*2.2 if loop_gain_db>0 else 0))/.299792458+18.
        slot=max(slot,np.ceil(flight/T)*T)
        issue=max(issue,slot*S)
    per_slot=slot*SPEED
    cdb,pdb=b['coupler_db'],b['passive_db_cm']
    depth=int(np.log2(S))
    partial_depth=partial_depth or R
    if R%partial_depth:raise ValueError("Each partial-sum branch needs a whole number of input rails.")
    stage_delay=(np.arange(R)%partial_depth)*length*2.281/2.2
    # Additional independently crossed rows reach the other side of the bank
    # on a second passive layer (two transitions plus crossed guides).
    cross=.30+.0021*(m-1)/2
    input_extra=0.
    input_rf=0.
    if method=='butterfly':
        per_group=copies//front_groups
        couplers=R*(front_groups-1+front_groups*(2*(S-1)+max(0,per_group-S)))
        replay_mm=R*front_groups*depth*S/2*per_slot
        path_db=(np.log2(front_groups)+2*depth+max(0,np.log2(per_group/S)))*cdb+max(0,10*np.log10(S/per_group))
        input_db=path_db+np.arange(S)*per_slot*pdb/10
        input_mzis=0
    elif method=='return':
        couplers=R*(2*(copies-1)+2*int(read_tap<1))
        # Two matched optical arms and the remaining storage delay. The guided
        # matrix track is already counted, on only one of the two arms.
        matrix_flight=signal_reuse*length*2.437/2.2
        common_delay=max(0.,per_slot-matrix_flight-gate_mm*2.23/2.2-(loop_gain_length if loop_gain_db>0 else 0))
        replay_mm=R*(common_delay+(matrix_flight if read_tap<1 else 0))
        input_db=np.full(S,np.log2(copies)*cdb+int(read_tap<1)*cdb)
        input_mzis=R
        input_rf=R*single_drive(gate_mm,T+24.)[2]
    elif method in ('tap','hybrid'):
        burst=1 if method=='tap' else burst
        if S%burst or burst>copies:raise ValueError('Each passive burst needs its own time and spatial ports.')
        visits=S//burst
        bd=int(np.log2(burst))
        couplers=R*(2*(burst-1)+copies-burst)
        replay_mm=R*per_slot*(burst+bd*burst/2)
        loop_db=2*(b['switch_db']+gate_mm*.15/10)+burst*per_slot*pdb/10
        survival=10**(-loop_db/10)
        remaining=np.cumsum(survival**(-np.arange(visits)))
        input_db=np.full(S,10*np.log10(remaining[-1]/visits)+(2*bd+np.log2(copies/burst))*cdb+2*(b['switch_db']+gate_mm*.15/10))
        input_db+=np.tile(np.arange(burst),visits)*per_slot*pdb/10
        tap=1/remaining[::-1]
        # A terminated traveling-wave tap holds its commanded voltage over the
        # optical word. Smooth transitions and one independent injection MZI
        # per rail use the same measured-model electrode energy as the shutter.
        one=single_drive(gate_mm,T+14)[2]
        input_rf=R*one*(1+np.sum((2*np.arcsin(np.sqrt(tap))/np.pi)**2))
        input_mzis=2*R
    else:
        raise ValueError(method)
    input_db=input_db[:,None]+stage_delay[None,:]*pdb/10+cross+b['signal_add_db']
    taps=2**int(np.ceil(np.log2(max(2*D,128))))
    if fold>1:
        collect=natural_collector_geometry(fold,m,hold,taps) if fold<8 else eight_residues(m,hold,taps)
        cc,ct,cd=[collect[k] for k in ('row_collector_couplers','trim_sites','differential_delay_mm')]
        cd*=T/(1000/24)
        filt_depth=collect['worst_coupler_depth']
        sub=fold;count=round(fold*hold)
    else:
        aperture=Fraction(str(hold)).limit_denominator(16);sub=aperture.denominator;count=aperture.numerator
        if sub&(sub-1) or abs(float(aperture)-hold)>1e-9:raise ValueError('Use a binary-denominator FIR aperture.')
        levels=range(int(np.log2(sub)),int(np.log2(taps)))
        nodes=sum(min(2**k,m) for k in levels)
        repetitions=[len(range(r,count,sub)) for r in range(sub)]
        extra=sum(q-1 for q in repetitions)
        cc=2*nodes+sub*int(np.log2(sub))//2+2*extra+sub-1;ct=nodes+extra+sub-1
        cd=(sum(min(2**k,m)/2**(k+1) for k in levels)+sum(q*(q-1)/2 for q in repetitions)+(sub-1)/2)*T*SPEED
        filt_depth=2*np.log2(taps)+2*np.ceil(np.log2(max(repetitions)))
    repetitions=np.array([len(range(r,count,sub)) for r in range(sub)])
    aperture_db=20*np.log10(np.sqrt(sub*np.sum(repetitions**2))/count)
    # Separate spectral interleaver recombines the aligned residue outputs.
    res_delay=fold*(fold-1)/2*per_slot
    res_c=2*(fold-1)
    dest_depth=int(np.log2(R))
    dest_delay=R/2*dest_depth*fold*per_slot
    shutter_delay=R*(gate_mm+.5)*2.23/2.2
    output_db=np.empty(S)
    for step in range(S):
        r,o=divmod(step,fold)
        physical=(fold-1-o+(R-1-r)*fold)*per_slot
        output_db[step]=aperture_db+(filt_depth+2*np.log2(fold))*cdb+physical*pdb/10+(
                dest_depth+1)*(b['switch_db']+gate_mm*.15/10)+b['native_output_mode_db']
    _,_,output_rf=output_clock(R,fold,slot,issue,gate_mm,gate_width,word=T)
    matrix=R*m; gains=R*(int(output_gain)+front*front_groups+int(method=="return" and loop_gain_db>0))
    areas=dict(matrix_tracks=matrix*length*a['width_mm'],guide_access=4*matrix*a['access_each_mm2'],
               weight_phase_trims=matrix*a['trim_mm2'],pump_landings=2*(matrix+gains)*a['landing_mm2'],
               gain_guides=gains*a['area_per_restorer_mm2']+(output_gain*max(0,out_length-4.8)+front*front_groups*max(0,front_length-.84))*R*a['width_mm'],
               sideband_filters=2*gains*.75,input_couplers=couplers*a['splitter_mm2'],
               input_delays=(replay_mm+sum(stage_delay))*a['passive_width_mm'],
               input_switches=input_mzis*gate_mm*a['switch_width_mm'],
               collector=(cc+res_c)*a['splitter_mm2']+ct*a['filter_trim_mm2']+(cd+res_delay)*a['passive_width_mm'],
               output_alignment=(dest_delay+shutter_delay)*a['passive_width_mm'],
               output_switches=(2*R-1)*gate_mm*a['switch_width_mm'])
    deskew=m*(signal_reuse-1)/2*length*2.437/2.2
    velocity_trim=m*(R-1)*length*abs(2.437-2.281)/2.2 if signal_reuse>1 else 0.
    areas['row_alignment']=(deskew+velocity_trim)*a['passive_width_mm']
    groups=R//partial_depth
    areas['parallel_partial_sum_couplers']=m*(groups-1)*(a['splitter_mm2']+a['trim_mm2'])
    extra=dict(partial_sum_groups=groups,guides_along_one_row=partial_depth)
    if method=='return':
        leg_db=np.log2(copies)*cdb+.15+int(read_tap<1)*cdb
        common_db=cdb+common_delay*pdb/10+b['switch_db']+gate_mm*.15/10
        extra.update(return_leg_db=leg_db,return_common_db=common_db,bypass_db=matrix_flight*pdb/10,
                   return_delay_mm=common_delay,minimum_feedback_flight_ps=flight,read_tap=read_tap)
    area=sum(areas.values());ports=2*(matrix+gains)+2*R
    return dict(matrix_guides=matrix,amplifier_guides=gains,total_guides=matrix+gains,
                weight_loops=matrix,weight_packets_per_loop=S,pump_ports=2*(matrix+gains),
                issue_ns=issue/1000,slot_ps=slot,complex_tmac_s=N**2/issue,
                sites_mm2=area,site_breakdown_mm2=areas,four_edge_port_floor_mm2=(.127*ports/4)**2,
                output_rf_pj=output_rf,input_rf_pj=input_rf,input_db=input_db,output_db=output_db,
                input_replay_loops=R if method in ('tap','hybrid','return') else 0,spatial_signal_copies=copies,signal_uses_per_copy=signal_reuse,temporal_and_fanout_couplers=couplers,
                collector_couplers=int(cc+res_c),eo_sites=2*R-1+input_mzis,taps=taps,collector_normalization_db=float(aperture_db),front_guides_per_rail=front_groups*int(front),**extra)


@lru_cache(maxsize=32)
def gate_samples(rails,fs,mm,width,word=T):
    clock,shutters,_=field_trace(mm,width,2)
    local=(np.arange(3*fs)/fs-1.5)*word
    result=[]
    for r in range(rails):
        u=np.interp(local,clock,shutters[r%2],left=0.,right=0.)
        result.append(np.sqrt(1-.01**2)*u+.01j*np.sqrt(np.maximum(0.,1-u**2)))
    return np.asarray(result)


@lru_cache(maxsize=32)
def tap_waveforms(port,steps,slot,issue,mm,width,fs):
    """Actual variable-MZI extraction clock and surviving field on each visit."""
    T=port.word_ps
    n=round(issue/.125);dt=issue/n;t=np.arange(n)*dt
    loop_db=2*(.15+mm*.15/10)+slot*SPEED*.036/10
    survival=10**(-loop_db/10)
    tap=1/np.cumsum(survival**(-np.arange(steps)))[::-1]
    clock,drive,inject=single_drive(mm,width)
    cmd=np.zeros(n)
    targets=2*np.arcsin(np.sqrt(tap))/np.pi
    for s,target in enumerate(targets):
        center=s*slot+T/2
        i=np.arange(round(257/dt)+4)+int(np.floor((center+clock[0])/dt))
        np.add.at(cmd,i%n,target*np.interp(i*dt-center,clock,drive,left=0.,right=0.))
    cmd=np.clip(cmd,-8.,8.)
    power=float(np.dot(cmd,cmd)*dt/50/.65)
    H=line_response(mm,np.fft.rfftfreq(n,dt))
    theta=np.pi/2*np.fft.irfft(np.fft.rfft(cmd)*H,n=n)
    angle=(np.arange(3*fs)/fs-1)*T
    cn=.01;ct=np.sqrt(1-cn**2)
    product=np.ones(3*fs,complex);fields=[]
    for s in range(steps):
        phase=np.interp(s*slot+angle,t,theta,period=issue)
        sin,cos=np.sin(phase),np.cos(phase)
        fields.append(product*(ct*sin+1j*cn*cos)/np.sqrt(tap[s]))
        if s+1<steps:product=product*(ct*cos+1j*cn*sin)/np.sqrt(1-tap[s])
    return np.asarray(fields),port.rails*(power+inject)


def eight_residues(paths,hold,taps):
    """Eight-port passive sorter followed by eight shorter native FIR trees."""
    r=8;levels=int(np.log2(taps//r))
    occupied=np.minimum(2**np.arange(levels),paths)
    counts=[len(range(a,round(r*hold),r)) for a in range(r)]
    inner=r*sum(occupied)
    length=sum(occupied/(2.**np.arange(1,levels+1)))
    equal=len(set(counts))==1
    if equal:
        couplers=2*(r-1)*paths+2*r*(counts[0]-1)
        trims=(r-1)*paths+r*(counts[0]-1)
        length+=paths*np.log2(r)/2+r*counts[0]*(counts[0]-1)/2
    else:
        couplers=(r-1+r*3//2+2*sum(q-1 for q in counts))*paths
        trims=(r-1+sum(q-1 for q in counts))*paths
        length+=paths*((r-1)/2+sum(q*(q-1)/2 for q in counts))
    return dict(row_collector_couplers=2*inner+couplers,trim_sites=inner+trims,
                differential_delay_mm=length*T*SPEED,worst_coupler_depth=2*np.log2(taps)+2*np.ceil(np.log2(max(counts))))


@lru_cache(maxsize=24)
def shared_shutter(rails,fold,slot,issue,mm,width,word=T):
    n=round(issue/.125);dt=issue/n; t=np.arange(n)*dt
    clock,drive,_=single_drive(mm,width)
    cmd=np.zeros(n)
    for center in (np.arange(rails)*fold+fold-1)*slot+word/2:
        ix=np.arange(round(257/dt)+4)+int(np.floor((center+clock[0])/dt))
        np.add.at(cmd,ix%n,np.interp(ix*dt-center,clock,drive,left=0.,right=0.))
    cmd=np.clip(cmd,-8.,8.)
    theta=np.pi/2*np.fft.irfft(np.fft.rfft(cmd)*line_response(mm,np.fft.rfftfreq(n,dt)),n=n)
    return t,np.sqrt(1-.01**2)*np.sin(theta)+.01j*np.cos(theta),float(np.dot(cmd,cmd)*dt/50/.65)
