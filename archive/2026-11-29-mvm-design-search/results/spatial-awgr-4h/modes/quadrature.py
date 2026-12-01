"""Arbitrary real matrix on a quadrature-packed spatial WDM port.

One unencoded high tone per native rail makes both a transmitted signal and a
phase-conjugated idler. Two independent complex-antilinear Fourier/DFG banks
carry the four real degrees of freedom per pair of complex optical coordinates.
"""
from dataclasses import dataclass,replace,asdict
import math,sys,json
import numpy as np
from weak import HERE,HPJ,site_prices,layout
sys.path.insert(0,str(HERE))
from ring import Ring,native_weights,propagate
sys.path.insert(0,str(HERE))
from audit import floorplan,optical_calendar
from electrical import gate_schedule

@dataclass(frozen=True)
class Front:
    amplitude:float=.79
    upper_guide_db:float=.35
    lower_port_db:float=.65
    combining_excess_db:float=.15
    final_fraction_A:float=.5
    bankB_parallel:int=0
    bankB_slot_ps:float=0.
    arm_phase_rms:float=.004
    bank_delay_ps:float=0.
    bank_delay_jitter_fs:float=0.
    bank_gdd_ps2:float=0.
    fit_bank_phase_slope:bool=True
    front_reads:int=96
    front_pump_lap_db:float=1.08
    front_coupling:float=.868
    front_nslices:int=3
    front_walk_ps:float=.15
    front_carrier_jitter:float=.01
    front_current_calibrate:bool=True
    front_relative_slope:float=1.
    front_signal_tap:float=1.
    front_through_mix:float=-1.
    front_bypass_db:float=.045
    front_bypass_phase_rms:float=.003
    front_shared_pump:bool=False
    front_tree_layer_db:float=.025
    front_fit:str='none'
    front_fit_samples:int=16
    front_probe_scale:float=1.
    front_idler_walk_ps:float=0.
    front_ppln_mm:float=0.
    front_native_db_cm:float=0.
    front_high_db_cm:float=0.
    weight_fit_reuse:bool=False
    temporal_weave:bool=False
    weave_selector_db:float=.16
    weave_delay_db_per_cm:float=.08
    weave_edge_ps:float=3.
    weave_margin_ps:float=3.
    weave_alignment_fs:float=3.
    duplex_guide:bool=False
    duplex_gain_A:float=.64
    duplex_gain_B:float=.64
    duplex_cross_db:float=46.
    duplex_signalB_walk_ps:float=0.
    duplex_pumpB_walk_ps:float=.15
    duplex_extra_relative:float=0.
    duplex_extra_mismatch_rad:float=0.
    duplex_sections_A:tuple=()
    duplex_sections_B:tuple=()
    duplex_native_db_cm:float=0.
    duplex_high_db_cm:float=0.
    duplex_material_note:str=''

def decompose(w):
    k=len(w)//2;a,b,c,d=w[:k,:k],w[:k,k:],w[k:,:k],w[k:,k:]
    return .5*(a+d+1j*(c-b)),.5*(a-d+1j*(c+b))

def real_program(A,B):
    return np.block([[(A+B).real,-(A-B).imag],[(A+B).imag,(A-B).real]])

def mix_real(z):return np.concatenate((z.real,z.imag),axis=-1)

def bank_b_config(c,x):
    if not x.bankB_parallel:return c
    if x.temporal_weave or x.duplex_guide:raise ValueError('Unequal parallel counts require independent physical banks')
    if c.teeth%x.bankB_parallel:raise ValueError('The B bank must span its native Fourier orders')
    va=c.modes*c.teeth//c.parallel;vb=c.modes*c.teeth//x.bankB_parallel
    slot=x.bankB_slot_ps or c.slot_ps*(va-1)/(vb-1)
    if abs((va-1)*c.slot_ps-(vb-1)*slot)>.02:raise ValueError('Paired-bank signal packet completions must coincide')
    extra=(slot-c.slot_ps)*.299792458/2.2/10*.08
    return replace(c,parallel=x.bankB_parallel,slot_ps=slot,lap_db=c.lap_db+extra,idler_lap_db=c.idler_lap_db+extra)

def cell(c,x):
    m,k,p=c.modes,c.teeth,c.parallel;n=2*m*k
    d=asdict(c);db=asdict(bank_b_config(c,x));base=layout(d);second=layout(db)
    basefp=floorplan(d);secondfp=floorplan(db);site=site_prices();gates=gate_schedule(d);gatesB=gate_schedule(db)
    # Two conventional arms have two separate native output amplifiers,
    # whereas the quadrature processor combines its partials before one.
    # A high/low dichroic pair belongs on every front guide. The lower
    # polarization transition hands both outputs to the native arm inputs.
    fl=x.front_ppln_mm or c.ppln_mm
    front=m*(site['ppln']*fl/5+2*site['triplexer']+2*site['carrier_trim']+site['local_couplers']+.08)
    if x.front_signal_tap<1:
        front+=m*(2*site['local_couplers']+site['carrier_trim']+fl*c.pitch_mm)
    if x.front_shared_pump:front+=2*(m-1)*site['local_couplers']
    saved=m*(site['gain_die']+site['mode_and_band_filter'])
    floor=base['counted_area_mm2']+second['counted_area_mm2']+front-saved
    extra=m*(.70+.35+.6*.11)+.75*(.10+.127*(2*m-1))
    occupied=basefp['nominal_occupied_optical_mm2']+secondfp['nominal_occupied_optical_mm2']+front+extra-saved
    rate=min(base['rate_gvec_s'],second['rate_gvec_s']);ng=gates['device_pulses']+gatesB['device_pulses']
    gj=(gates['equivalent_device_ps_linear_ramps']+gatesB['equivalent_device_ps_linear_ramps'])/50.
    clock=optical_calendar(d);clockB=optical_calendar(db);logical_guides=m*(p+db['parallel'])
    if x.temporal_weave:
        from audit import delay_area,V_MM_PER_PS
        packed=dict(d,pack_vectors=2,pack_pattern='burst');clock=optical_calendar(packed)
        if not clock['pass_signal_packet'] or not clock['pass_idler_packet']:
            raise ValueError('Interleaved complex partials collide in the core')
        gap=c.slot_ps/2;L=gap*V_MM_PER_PS
        selectors=2*m*site['eo_gate_including_guard_and_register_selectors']*c.gate_mm/4
        floor=base['counted_area_mm2']+front+selectors+2*m*L*c.pitch_mm
        occupied=basefp['nominal_occupied_optical_mm2']+front+extra+selectors+2*m*delay_area(L,1)
        ng+=2*m;gj+=2*m*(1000/c.spacing_ghz+2*x.weave_margin_ps+2*x.weave_edge_ps/3)/50.
        logical_guides=m*p;saved=0.
    if x.duplex_guide:
        if x.temporal_weave:raise ValueError('Duplex and twin-slot are separate physical alternatives')
        sts=m if c.common_bus in ('signal','both') else m*p
        nselect=(1 if c.route=='travel' else 3)*sts+2*m
        section=nselect*site['eo_gate_including_guard_and_register_selectors']*c.gate_mm/4
        section+=2*m*max(0,p-1)*site['local_couplers']+2*m*p*(.35+.04)+m*p*site['carrier_trim']
        # A second physical signal loop and both high-mode access ports
        # remain. The common nonlinear core and its one idler return do not
        # need a second PPLN, idler loop, output filter or SOA.
        rail=basefp['area_ledger']
        add_delay=sum(v for key,v in rail.items() if key.startswith('signal_') or key in
                      ('private_branch_initial_delay','one_period_input_guard','alternate_native_input_offsets','neighbor_access'))+.5*rail['local_access']
        vel=.299792458/2.2;T=1000/c.spacing_ghz;extra_length=sts*max(0.,c.slot_ps*vel-c.gate_mm-c.ppln_mm-.5)+m*T*vel
        dbr=(p-1)/(p if c.route=='travel' else k)*T*vel
        extra_length+=(m*p*dbr if c.common_bus in ('signal','both') else .5*m*p*dbr)
        if c.route=='serpentine':extra_length+=m/2*(1-p/k)*T*vel
        floor=base['counted_area_mm2']+front+section+extra_length*c.pitch_mm
        occupied=basefp['nominal_occupied_optical_mm2']+front+extra+section+add_delay
        logical_guides=m*p;saved=0.
        # Duplicate all source-related S gates. The native final receiver
        # and the output-register extraction remain shared.
        shared=[q for q in gates['groups'] if q['purpose'].startswith('idler register extraction')]
        ng-=sum(q['physical_pulses_per_vector'] for q in shared)
        gj-=sum(q['physical_pulses_per_vector']*(q['flat_top_ps']+2*q['rise_and_fall_each_ps']/3)/50. for q in shared)
    return dict(real_n=n,complex_native=m*k,area_site_floor_mm2=floor,nominal_occupied_optical_mm2=occupied,
                return_geometry_ok=basefp['positive_flight'] and secondfp['positive_flight'] and clock['pass_signal_packet'] and clockB['pass_signal_packet'],physical_clock_margin_ps=min(clock['signal_margin_ps'],clockB['signal_margin_ps']),
                physical_dfg_guides=logical_guides+m,front_DFG_guides=m,independent_returned_weight_spectra=m*(p+db['parallel']),
                arm_parallelism=[p,db['parallel']],arm_physical_slots_ps=[c.slot_ps,db['slot_ps']],last_interaction_time_ps=(m*k//p-1)*c.slot_ps,
                simultaneous_programmable_high_spectra=logical_guides*(2 if x.duplex_guide else 1),temporal_weave=x.temporal_weave,
                duplex_common_idler=x.duplex_guide,distinct_high_spatial_modes_per_guide=2 if x.duplex_guide else 1,
                external_native_rails=m,teeth_per_native_rail=k,independent_real_coordinates_per_tooth=2,
                arbitrary_high_teeth_per_weight_spectrum=2*k-1,single_tone_front_spectra=m,
                gain_dies=m,extra_optical_front_mm2=front+extra,merged_gain_and_filter_savings_mm2=saved,
                area_note=('One five-wave core per branch, one idler return, two separately routed signal returns, two high ports, front conjugators.' if x.duplex_guide else ('One ring holds two finite partial packets half a lap apart; two local delays, two selectors and one final combiner per rail.' if x.temporal_weave else 'Two full ring cells, front guides, routers, fiber and collectors, shared output amplifier/filter per rail.')),
                rate_Gvec_s=rate,TOPS=2*n*n*rate/1000,
                core_nonlinear_visits_per_vector=(1 if x.duplex_guide else 2)*m*m*k,front_nonlinear_visits_per_vector=m,
                useful_real_mac_per_core_DFG_transit=(4 if x.duplex_guide else 2)*k,physical_gate_pulses_per_vector=ng,voltage_edges=2*ng,gate_pj_1V=gj)

class QuadStage:
    def bank(self,c,seed):return Ring(c,seed)
    def __init__(self,c,f,seed):
        self.c=c;self.f=f;self.m=c.modes;self.k=c.teeth;self.nc=self.m*self.k;self.seed=seed
        self.A=self.bank(replace(c,leak_comp=0.),seed+101);self.B=self.bank(replace(bank_b_config(c,f),leak_comp=0.),seed+(101 if f.temporal_weave else 203))
        self.A.issue_ns=self.B.issue_ns=max(self.A.issue_ns,self.B.issue_ns)
        self.r=r=self.A;self.front_a=10**(-f.lower_port_db/20);self.up_eta=10**(-f.upper_guide_db/20)
        self.combine=10**(-f.combining_excess_db/20)/math.sqrt(2)
        if f.duplex_guide:self.combine=1.
        if not 0<f.final_fraction_A<1:raise ValueError('Both independent complex matrix terms require a nonzero output combiner arm')
        self.share_a=math.sqrt(2*f.final_fraction_A) if not f.duplex_guide else 1.
        self.share_b=math.sqrt(2*(1-f.final_fraction_A)) if not f.duplex_guide else 1.
        self.bank_omega=2*np.pi*(r.f-r.mid)/r.T
        self.bank_static=np.exp(-1j*(self.bank_omega*f.bank_delay_ps+.5*self.bank_omega**2*f.bank_gdd_ps2))
        native_omega=2*np.pi*(np.arange(self.k)-r.mid)/r.T
        output_tilt=np.exp(-1j*(native_omega*f.bank_delay_ps+.5*native_omega**2*f.bank_gdd_ps2))
        self.bank_code=np.tile(output_tilt,self.m) if f.fit_bank_phase_slope and not f.duplex_guide else np.ones(self.nc,complex)
        self.pre_a=self.pre_b=self.post_a=self.post_b=1.;self.weave_window=1.
        if f.temporal_weave:
            from wrappers import rotation
            # A is delayed at the output, B at the input. Both see one
            # extra half-lap path and the two equally priced gate sites.
            L=.5*c.slot_ps*.299792458/2.2
            gate=10**(-f.weave_selector_db/20);link=10**(-L/10*f.weave_delay_db_per_cm/20)
            self.pre_a=gate;self.pre_b=gate*link;self.post_a=gate*link;self.post_b=gate
            t=np.arange(3*r.fs)/r.fs-1;margin=f.weave_margin_ps/r.T
            self.weave_window=np.sin(rotation(t+margin,f.weave_edge_ps/r.T))*np.cos(rotation(t-1-margin,f.weave_edge_ps/r.T))
        self.u=f.front_coupling
        return_db=f.front_pump_lap_db+(2*math.ceil(math.log2(self.m))*f.front_tree_layer_db if f.front_shared_pump else 0.)
        self.return_amp=10**(-return_db/20)
        if f.front_reads>1 and not 0<self.u<1:raise ValueError('Resident front requires a physical coupler')
        self.front_mask=np.zeros((self.m,3*r.fs),complex)
        self.front_mask[:,r.sl]=f.amplitude*np.exp(2j*np.pi*(self.k-1)*r.t)
        phase=np.exp(-1j*np.pi*(r.f-2*r.mid)*f.front_walk_ps/r.T/max(1,f.front_nslices))
        self.front_half=phase;self.front_mean=None
        self.front_i_half=np.exp(-1j*np.pi*(r.f-r.mid)*f.front_idler_walk_ps/r.T/max(1,f.front_nslices))
        self.rev=np.arange(self.nc).reshape(self.m,self.k)[:,::-1].reshape(-1)
        dc=r.code[::-1].conj()/r.code
        if f.front_relative_slope<=0 or not 0<f.front_signal_tap<=1:raise ValueError('Positive front slope and tap required')
        self.front_norm=math.sqrt(2*HPJ*c.bright*r.speed*c.slope*f.front_relative_slope)
        self.tapped=f.front_signal_tap<1;self.ft=math.sqrt(f.front_signal_tap);self.fb=math.sqrt(1-f.front_signal_tap)
        self.bypass=10**(-f.front_bypass_db/20)
        active=self.ft*math.cosh(f.amplitude);through=self.fb*self.bypass
        eta=(active**2/(through**2+active**2) if f.front_through_mix<0 else f.front_through_mix)
        if not 0<=eta<=1:raise ValueError('Front through-port recombination must be passive')
        self.mix=math.sqrt(eta);self.other=math.sqrt(1-eta)
        self.d=np.tile(dc,self.m)*self.ft*math.sinh(f.amplitude)*self.front_a*self.pre_a
        self.gs=(self.mix*active+self.other*through)*self.front_a*self.pre_b
        self.LA=self.leak(r);self.LB=self.leak(self.B)
        self.duplex=None
        if f.duplex_guide:
            from duplex import Duplex
            self.duplex=Duplex(self)
        if f.front_fit not in ('none','loaded scalar','loaded matrix','weak matrix'):raise ValueError('Unknown front calibration')
        self.Ds=self.Di=None
        if f.front_fit!='none':self.calibrate_front()
        self.reusable_weight_fit=None
    def leak(self,r):
        l=np.zeros((self.nc,self.nc),complex)
        if not self.c.leak_comp:return l
        part=r.leakage();idx=np.arange(self.k)
        for b in range(self.m):
            for a in range(self.m):l[b*self.k+idx,a*self.k+idx]=part[b,:,a]
        return l
    def encode(self,x):return self.r.encode(x[:,:self.nc]+1j*x[:,self.nc:])
    def decode(self,y):return mix_real(self.r.decode(y))
    def amplifier_state(self,streams,calibration=False):
        c=self.c;cap=math.log(10)*min(c.cap_db,c.gain_db+c.trim_db)/10
        if calibration:
            rho=.35**(self.r.issue_ns/1.2)
            cap-=2*c.teeth*c.bright*HPJ*rho/max(1e-20,(1-rho)*c.sat_pj)
        return np.full((streams,self.m),cap)
    def amplify(self,pre,state,rng):return self.r.amplify(pre,state,rng)
    def calibrate_front(self):
        f=self.f;r=self.r;k=self.k;rng=np.random.default_rng(self.seed+16931)
        if f.front_fit=='weak matrix':probes=1e-5*np.eye(k,dtype=complex)
        else:
            count=max(k+8,f.front_fit_samples) if f.front_fit=='loaded matrix' else f.front_fit_samples
            probes=f.front_probe_scale*(rng.normal(size=(count,k))+1j*rng.normal(size=(count,k)))
        ds=[];di=[]
        for j in range(0,len(probes),8):
            z=probes[j:j+8];x=np.tile(z,(1,self.m));s,i,*_=self.converter(r.encode(x),rng,training=True)
            ds.append(r.decode(s)[:,:k]*self.pre_b);di.append(r.decode(i)[:,:k]*self.pre_a)
        vs=np.concatenate(ds);vi=np.concatenate(di)
        if f.front_fit=='weak matrix':S=vs.T/1e-5;I=vi.T/1e-5
        elif f.front_fit=='loaded matrix':
            S=np.linalg.lstsq(probes,vs,rcond=1.e-7)[0].T
            I=np.linalg.lstsq(probes.conj(),vi,rcond=1.e-7)[0].T
        else:
            in0=self.d[:k]
            gain_s=np.vdot(probes,vs)/np.vdot(probes,probes)
            expected=probes[:,::-1].conj()*in0
            gain_i=np.vdot(expected,vi)/np.vdot(expected,expected)
            S=np.eye(k)*gain_s;I=np.diag(in0*gain_i)[:,::-1]
        self.Ds=np.kron(np.eye(self.m),S);self.Di=np.kron(np.eye(self.m),I)
        if max(np.linalg.cond(S),np.linalg.cond(I))>80:raise ValueError('Front conjugator inverse is ill-conditioned')
        self.invDs=np.kron(np.eye(self.m),np.linalg.inv(S.conj()));self.invDi=np.kron(np.eye(self.m),np.linalg.inv(I.conj()))
    def program(self,w):
        A,B=decompose(w);d=self.d;rev=self.rev
        # The direct (linear) facet leakage of the unconverted signal bank
        # belongs to A. The conjugate bank's direct leakage belongs to B.
        ca=self.combine*self.share_a*self.post_a*self.bank_code[:,None];cb=self.combine*self.share_b*self.post_b
        if self.Ds is None:
            wa=(A-cb*self.LB*self.gs)[:,rev]/(ca*d.conj()[None,:])
            wb=(B-ca*(self.LA*d[None,:])[:,rev])/(cb*self.gs)
        else:
            wa=((A-cb*self.LB@self.Ds)@self.invDi)/ca
            wb=(B-(ca*self.LA)@self.Di)@self.invDs/cb
        self.A.program(wa);self.B.program(wb)
        if self.duplex is not None:self.duplex.rescale()
    def converter(self,field,rng,ret=None,training=False,quantum_input=False):
        r=self.r;c=self.c;f=self.f;S=len(field)
        if c.read_gate_ps:captured=field*r.capture
        else:captured=field.copy();captured[...,:r.fs]=0.;captured[...,2*r.fs:]=0.
        s=np.ascontiguousarray(captured*self.front_norm);i=np.zeros_like(s);v=0.
        if c.vacuum and not training:
            sig=self.front_norm*math.sqrt(r.fs/(4*c.bright))
            vacuum=lambda:sig*(rng.normal(size=i.shape)+1j*rng.normal(size=i.shape))
            i+=vacuum()
            if not quantum_input:s+=vacuum()
            if self.tapped:v=vacuum()
        if self.tapped:
            bypass=self.fb*s-self.ft*v;s=np.ascontiguousarray(self.ft*s+self.fb*v)
        correction=self.front_mask if ret is None else self.front_mask-self.u*self.return_amp*self.front_mean
        drive=np.vdot(correction,correction).real/r.fs/(c.slope*f.front_relative_slope*r.speed*.25*self.up_eta**2)
        if f.front_reads>1:drive/=1-self.u*self.u
        if ret is None:p=np.broadcast_to(self.front_mask,(S,*self.front_mask.shape)).copy()
        else:
            ph=1. if training or not f.front_carrier_jitter else np.exp(1j*rng.normal(0,f.front_carrier_jitter,(S,self.m,1)))
            resident=ret*ph
            if f.front_shared_pump:resident=resident.mean(axis=1,keepdims=True)
            p=self.u*self.return_amp*resident+correction
        inc=np.vdot(p,p).real;steps=max(1,f.front_nslices)
        fl=f.front_ppln_mm or c.ppln_mm
        lstep=10**(-f.front_native_db_cm*fl/10/20/(2*steps))
        hstep=10**(-f.front_high_db_cm*fl/10/20/(2*steps))
        loss=lstep<1 or hstep<1
        if f.front_walk_ps or f.front_idler_walk_ps or loss:
            if f.front_walk_ps:p=r.advance(p,self.front_half**(-steps))
            if f.front_idler_walk_ps:i=r.advance(i,self.front_i_half**(-steps))
            for _ in range(steps):
                if f.front_walk_ps:p=r.advance(p,self.front_half)
                if f.front_idler_walk_ps:i=r.advance(i,self.front_i_half)
                if loss:s*=lstep;i*=lstep;p*=hstep
                s/=steps;i/=steps;p/=steps
                s=np.ascontiguousarray(s);i=np.ascontiguousarray(i);p=np.ascontiguousarray(p)
                propagate(s.size,s,i,p,max(1,c.steps//steps));s*=steps;i*=steps;p*=steps
                if loss:
                    s*=lstep;i*=lstep;p*=hstep
                    if c.vacuum and not training and lstep<1:
                        coupling=math.sqrt(1-lstep**4);s+=coupling*vacuum();i+=coupling*vacuum()
                if f.front_walk_ps:p=r.advance(p,self.front_half)
                if f.front_idler_walk_ps:i=r.advance(i,self.front_i_half)
            if f.front_walk_ps:p=r.advance(p,self.front_half**(-steps))
            if f.front_idler_walk_ps:i=r.advance(i,self.front_i_half**(-steps))
        else:propagate(s.size,s,i,p,max(3,c.steps))
        dep=(inc-np.vdot(p,p).real)/max(1e-30,inc)
        if self.tapped:
            phase=1. if training or not f.front_bypass_phase_rms else np.exp(1j*rng.normal(0,f.front_bypass_phase_rms,(S,self.m,1)))
            s=self.mix*s+self.other*bypass*self.bypass*phase
        return s*self.front_a/self.front_norm,i*self.front_a/self.front_norm,p,float(drive),float(dep)
    def flow(self,field,rng,ret=None,training=False):
        oldfront,ra,rb=ret if ret is not None else (None,None,None)
        direct,conj,newfront,drive,dep=self.converter(field,rng,oldfront,training)
        if self.f.temporal_weave and self.f.weave_alignment_fs and not training:
            om=-2j*np.pi*(self.r.f-self.r.mid)*self.c.spacing_ghz*1e-6
            direct=self.r.advance(direct,np.exp(om*rng.normal(0,self.f.weave_alignment_fs,(len(field),self.m,1))))
        if self.duplex is not None:
            a,ea,eb,sa,sb=self.duplex.flow(conj,direct,rng,ra,rb,training);b=0.
        else:
            a,ea,sa=self.A.flow(conj*self.pre_a*self.weave_window,rng,ra,training)
            b,eb,sb=self.B.flow(direct*self.pre_b*self.weave_window,rng,rb,training)
        phi=1. if training or not self.f.arm_phase_rms else np.exp(1j*rng.normal(0,self.f.arm_phase_rms,(len(field),self.m,1)))
        if self.duplex is None and (self.f.bank_delay_ps or self.f.bank_gdd_ps2 or self.f.bank_delay_jitter_fs):
            phase=self.bank_static
            if self.f.bank_delay_jitter_fs and not training:
                phase=phase*np.exp(-1j*self.bank_omega*rng.normal(0,self.f.bank_delay_jitter_fs*.001,(len(field),self.m,1)))
            a=self.r.advance(a,phase)
        if self.f.temporal_weave:
            a=a*self.weave_window;b=b*self.weave_window
            if self.f.weave_alignment_fs and not training:
                om=-2j*np.pi*(self.r.f-self.r.mid)*self.c.spacing_ghz*1e-6
                a=self.r.advance(a,np.exp(om*rng.normal(0,self.f.weave_alignment_fs,(len(field),self.m,1))))
        return self.combine*(self.share_a*self.post_a*a+phi*self.share_b*self.post_b*b),(newfront,ea,eb),dict(front=drive,front_depletion=dep,banks=sa['pump_pj']+sb['pump_pj'],bank_depletion=.5*(sa['depletion']+sb['depletion']))
    def initialize(self,w,seed):
        c=self.c;r=self.r;rng=np.random.default_rng(seed);target_w=w
        reuse=self.f.weight_fit_reuse and c.model_fit!='none'
        if reuse and c.model_fit not in ('scalar','block'):raise ValueError('Reusable calibration requires scalar or two-bank grouped fit')
        train_candidate=c.model_fit!='none' and (not reuse or self.reusable_weight_fit is None)
        if reuse and self.reusable_weight_fit is None:
            # This known normalized matrix is independent of all service W.
            w=native_weights(np.random.default_rng(self.seed+381051),len(w),'dense')
        if train_candidate or not reuse:self.program(w)
        if train_candidate:
            n=2*self.nc;X=rng.uniform(-math.sqrt(3),math.sqrt(3),(c.fit_samples,n))
            if c.model_fit in ('full','hybrid'):
                from scipy.linalg import hadamard
                X=hadamard(n).astype(float)*rng.choice([-1.,1.],n) if n.bit_count()==1 else np.linalg.qr(rng.normal(size=(n,n)))[0]*math.sqrt(n)
            goal=(X@w.T)*10**(c.fit_target_db/20)
            program=w.astype(complex);total=np.zeros(self.nc,complex)
            # A single complex output trim controls a permissible real 2x2
            # block in the supplied W program, with no extra optical device.
            for _ in range(c.fit_rounds):
                pred=[]
                for j in range(0,len(X),4):
                    pre,_,_=self.flow(self.encode(X[j:j+4]),rng,training=True)
                    _,clean,*_=self.amplify(pre,self.amplifier_state(len(pre),True),rng)
                    if clean is None:raise ValueError('Quadrature calibration overflows the output')
                    pred.append(r.decode(clean))
                pred=np.concatenate(pred).reshape(-1,self.m,self.k);tg=(goal[:,:self.nc]+1j*goal[:,self.nc:]).reshape(pred.shape)
                if c.model_fit in ('full','hybrid'):
                    diff=mix_real((tg-pred).reshape(-1,self.nc));program=program.real+c.fit_strength*diff.T@X/n
                elif c.model_fit=='block':
                    A0,B0=decompose(w);Aa,Bb=decompose(program.real);cx=X[:,:self.nc]+1j*X[:,self.nc:]
                    baseA=(cx@A0.T).reshape(pred.shape);baseB=(cx.conj()@B0.T).reshape(pred.shape)
                    for site in range(self.m):
                        for j in range(0,self.k,c.fit_group_teeth):
                            end=min(j+c.fit_group_teeth,self.k);group=slice(j,end)
                            features=np.column_stack((baseA[:,site,group].ravel(),baseB[:,site,group].ravel()))
                            residual=(tg[:,site,group]-pred[:,site,group]).ravel()
                            gram=features.conj().T@features
                            reg=.035*np.trace(gram).real/2
                            delta=np.linalg.solve(gram+(reg+1e-12)*np.eye(2),features.conj().T@residual)
                            rows=slice(site*self.k+j,site*self.k+end)
                            Aa[rows]+=c.fit_strength*delta[0]*A0[rows];Bb[rows]+=c.fit_strength*delta[1]*B0[rows]
                    program=real_program(Aa,Bb)
                else:
                    ratio=(tg*pred.conj()).sum(axis=(0,2))/np.maximum(1e-20,(abs(pred)**2).sum(axis=(0,2)))
                    fac=np.repeat(1+c.fit_strength*(ratio-1),self.k);z=(program[:self.nc].real+1j*program[self.nc:].real)*fac[:,None]
                    program=np.concatenate([z.real,z.imag])
                self.program(program)
            if reuse:
                a,b=decompose(w);ca,cb=decompose(program.real)
                self.reusable_weight_fit=tuple(np.sum(mod*ori.conj(),axis=1)/np.maximum(1e-20,np.sum(abs(ori)**2,axis=1)) for mod,ori in ((ca,a),(cb,b)))
        if reuse:
            a,b=decompose(target_w);ra,rb=self.reusable_weight_fit
            self.program(real_program(ra[:,None]*a,rb[:,None]*b))
        if c.reads==1 and self.front_mean is not None:return
        train=self.encode(rng.uniform(-math.sqrt(3),math.sqrt(3),(4,2*self.nc)))
        _,(p,a,b),_=self.flow(train,rng,training=True);self.front_mean=np.mean(p,axis=0)
        if not self.f.front_current_calibrate:self.front_mean=self.front_mask.copy()
        if self.f.front_shared_pump:self.front_mean=np.broadcast_to(self.front_mean.mean(axis=0,keepdims=True),self.front_mean.shape)
        self.A.pmean=a;self.B.pmean=b

def replay_quad(c,f,seed=79019,calls=12,streams=1,kind='dense',depth=2,stage_engine=QuadStage,weights=native_weights,geometry=cell):
    n=2*c.modes*c.teeth;rng=np.random.default_rng(seed);wr=np.random.default_rng(seed+63111)
    geo=geometry(c,f);stages=[];W=[];returns=[None]*depth;states=[];stats=[[] for _ in range(depth)]
    for idx in range(depth):
        r=stage_engine(c,f,seed+917*idx);w=weights(wr,n,kind);r.initialize(w,seed+883*idx)
        stages.append(r);W.append(w);states.append(r.amplifier_state(streams))
    for j in range(calls):
        if j and c.fresh_matrices:
            if c.reads!=1:raise ValueError('Fresh W requires direct bank pumps')
            for h,stage in enumerate(stages):
                W[h]=weights(wr,n,kind);stage.initialize(W[h],seed+431*j+h)
        x=rng.uniform(-math.sqrt(3),math.sqrt(3),(streams,n))
        if kind in ('aligned','unit-aligned','near-null','householder'):x=np.ones((streams,n))
        truth=x;field=stages[0].encode(x)
        for h,(stage,w) in enumerate(zip(stages,W)):
            loc=stage.encode(stage.decode(field)@w.T);truth=truth@w.T;target=stage.encode(truth)
            pre,ret,stat=stage.flow(field,rng,returns[h]);r=stage.r;y,clean,states[h],amp,ase=stage.amplify(pre,states[h],rng)
            if y is None or not np.isfinite(y).all():raise ValueError('Quadrature loaded optical overflow')
            fr,a,b=ret
            returns[h]=(fr if f.front_reads>1 and (j+1)%f.front_reads else None,
                        a if c.reads>1 and (j+1)%c.reads else None,b if c.reads>1 and (j+1)%c.reads else None)
            err=(y-target)[...,r.sl];want=target[...,r.sl];p=np.sum(abs(want)**2,axis=(1,2));e=np.sum(abs(err)**2,axis=(1,2));lv=loc[...,r.sl]
            projection=np.sum(clean[...,r.sl]*lv.conj(),axis=(1,2))/np.maximum(1e-20,np.sum(abs(lv)**2,axis=(1,2)))
            gain=20*np.log10(np.maximum(1e-15,abs(projection)))
            native_error=np.sum(abs(stage.decode(y)-truth)**2,axis=0);native_target=np.sum(abs(truth)**2,axis=0)
            stats[h].append(dict(**stat,amp=amp,ase=ase,num=float(e.sum()),den=float(p.sum()),per=np.sqrt(e/p),gain=gain,
                                projection=projection,
                                outside=float(np.sum(abs(y[...,:r.fs])**2)+np.sum(abs(y[...,2*r.fs:])**2)),
                                outside_clean=float(np.sum(abs(clean[...,:r.fs])**2)+np.sum(abs(clean[...,2*r.fs:])**2)),
                                error_per_native=native_error,target_per_native=native_target,nnum=float(native_error.sum()),nden=float(native_target.sum())))
            field=y
        if j==0 or (j+1)%8==0:
            from residence_progress import report
            report(j+1,calls,stats,seed)
    result=[];windows=[]
    for stage,rr in zip(stages,stats):
        def energy(key,R):
            data=[x[key] for x in rr]
            if R==1 or calls>=R:return float(np.mean(data))
            return (data[0]+(R-1)*np.mean(data[1:]))/R
        front=energy('front',f.front_reads);banks=energy('banks',c.reads);amp=np.mean([x['amp'] for x in rr]);ase=np.mean([x['ase'] for x in rr]);cost=front+banks+amp+ase
        gains=np.concatenate([x['gain'] for x in rr]);errors=np.concatenate([x['per'] for x in rr]);res=dict(front_pump_pj=front,bank_pump_pj=banks,pump_pj=front+banks,soa_pj=amp,ase_pj=ase,pj_vector=cost,fj_mac=cost*1000/n**2,
              full_rms=math.sqrt(sum(x['num'] for x in rr)/sum(x['den'] for x in rr)),native_rms=math.sqrt(sum(x['nnum'] for x in rr)/sum(x['nden'] for x in rr)),min_local_gain_db=float(np.min(gains)),p05_local_gain_db=float(np.quantile(gains,.05)),p95_vector_full_rms=float(np.quantile(errors,.95)),front_depletion=float(np.mean([x['front_depletion'] for x in rr])),bank_depletion=float(np.mean([x['bank_depletion'] for x in rr])))
        res.update(native_reference_rms=math.sqrt(sum(x['nden'] for x in rr)/(calls*streams*n)),
            native_absolute_error_rms=math.sqrt(sum(x['nnum'] for x in rr)/(calls*streams*n)),max_vector_full_rms=float(np.max(errors)),
            emitted_power_outside_T_over_target=sum(x['outside'] for x in rr)/sum(x['den'] for x in rr),
            coherent_output_outside_T_over_target=sum(x['outside_clean'] for x in rr)/sum(x['den'] for x in rr),
            full_3T_aperture_rms=math.sqrt(sum(x['num']+x['outside'] for x in rr)/sum(x['den'] for x in rr)),
            peak_programmed_high_A_W=stage.A.mask_scale**2/(stage.A.c.slope*stage.r.speed*stage.r.T),
            peak_programmed_high_B_W=stage.B.mask_scale**2/(stage.B.c.slope*stage.r.speed*stage.r.T),
            peak_incident_front_W_per_rail=f.amplitude**2/(c.slope*f.front_relative_slope*stage.r.speed*stage.r.T))
        projected=np.concatenate([x['projection'] for x in rr])
        res.update(minimum_inphase_native_field_ratio=float(projected.real.min()),local_phase_p95_abs_deg=float(np.quantile(abs(np.angle(projected,deg=True)),.95)))
        coordinate_rms=np.sqrt(sum(x['error_per_native'] for x in rr)/np.maximum(1e-30,sum(x['target_per_native'] for x in rr)))
        res.update(native_coordinate_median_rms=float(np.median(coordinate_rms)),native_coordinate_p95_rms=float(np.quantile(coordinate_rms,.95)),
            native_coordinate_worst_rms=float(np.max(coordinate_rms)),fraction_coordinates_under_10pct=float(np.mean(coordinate_rms<=.10)),
            fraction_coordinates_under_15pct=float(np.mean(coordinate_rms<=.15)))
        result.append(res)
        cuts=sorted(set(min(calls,z) for z in (0,1,8,32,96,256,calls)))
        windows.append([dict(first=lo+1,last=hi,full_rms=math.sqrt(sum(x['num'] for x in rr[lo:hi])/sum(x['den'] for x in rr[lo:hi])),
                    min_local_db=float(np.min(np.concatenate([x['gain'] for x in rr[lo:hi]]))),front_drive_pj=float(np.mean([x['front'] for x in rr[lo:hi]])),
                    bank_drive_pj=float(np.mean([x['banks'] for x in rr[lo:hi]]))) for lo,hi in zip(cuts,cuts[1:])])
    probes=0 if c.model_fit=='none' else (n if c.model_fit in ('full','hybrid') else c.fit_samples)*c.fit_rounds
    return dict(config=asdict(c),front=asdict(f),architecture='arbitrary real quadrature-packed DFG',kind=kind,real_n=n,seed=seed,calls=calls,streams=streams,
             stages=result,depth=depth,area_and_parts=geo,rate_gvec_s=geo['rate_Gvec_s'],tops=geo['TOPS'],site_delay_facet_mm2=geo['area_site_floor_mm2'],
             per_matrix_model_fit_probes=0 if f.weight_fit_reuse else probes,
             independent_fixed_calibration_matrix_probes_per_device=probes if f.weight_fit_reuse else 0,
             front_calibration_samples=c.teeth if f.front_fit=='weak matrix' else (max(c.teeth+8,f.front_fit_samples) if f.front_fit=='loaded matrix' else (f.front_fit_samples if f.front_fit=='loaded scalar' else 0)),
             mean_return_reference_model_vectors_per_resident_W=4 if c.reads>1 else 0,residence_windows=windows,
             core_with_1V_gate_fj=max(s['fj_mac'] for s in result)+geo['gate_pj_1V']*1000/n**2,
             all_rail_DC_headroom_mW_10fJ=(.01*n*n-max(s['pj_vector'] for s in result)-geo['gate_pj_1V'])*geo['rate_Gvec_s'])
