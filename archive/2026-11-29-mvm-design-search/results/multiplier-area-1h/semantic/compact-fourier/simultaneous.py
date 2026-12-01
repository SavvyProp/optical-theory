"""Two spectral SFG lanes and a simultaneous two-tone single-encounter native DFG."""
import argparse
import json
from math import sqrt
from pathlib import Path
import numpy as np
from probe import HERE, CompactStage, FixedCoupler, GEOMETRIES, GROUP_INDEX, C_MM_PS, assess_floorplan, delay_site, layout, windows
from inverse_program import COUPLING,PUMP_PHOTON_FJ
from grouped_circular_stress import depleted,to_time
from integrated_native import case
from interleaved_loops import clearance_calendar
from fourier64_register import field_windows
from ordinary_diagonals import flow


def masks(w,k,l,g,slope,tight=False):
    blocks=layout(w,k,l,g,slope); n=len(w);h=n//(k*l)
    scale=10**((.4*np.arange(h)+.5*(h-1-np.arange(h)))/20)
    bands=[slice(3*n*j,3*n*j+2*n-1) for j in range(l)]
    all_masks=np.concatenate([q[:,band]/scale[:,None] for q,_ in blocks for band in bands])
    idx=np.roll(np.arange(n),-1).reshape(k,l,h)
    out=[]
    for b in range(k):
        q=np.zeros_like(blocks[b][0])
        for j,band in enumerate(bands):q[:,band]=all_masks[idx[b,j]]*scale[:,None]
        if tight:
            shorter=np.zeros((h,2*n*(l-1)+2*n-1),complex)
            for j,band in enumerate(bands):
                shorter[:,2*n*j:2*n*j+2*n-1]=q[:,band]
            q=shorter
        out.append((q,idx[b,:,-1].tolist()))
    return out


def geometry(n,k,period,coherent,stored,name,switch_fill=False,tight=False,shared_ring_switch=False):
    g=GEOMETRIES[name];l=2;regs=l*k;h=n//regs
    cs=clearance_calendar(h+int(shared_ring_switch),40*(1+(h-1)/n),12.,period=period,db_cm=.03)
    mm=C_MM_PS/GROUP_INDEX;loops=k*int(coherent)
    def site(q,u):return dict(count=q,site_mm2_each=u,all_sites_mm2=q*u)
    devices={
       'nonlinear_gain_media':site(k+1,g.nonlinear_length_mm*g.nonlinear_site_width_mm),
       'data_idler_register_flush_and_guard_switches':site((3 if shared_ring_switch else 4)*k+2*(regs-1)+loops+1,g.gate_length_mm*g.gate_site_width_mm),
       'gain_dies':site(1,g.soa_site_mm2),'waveguide_triplexers':site(2*(k+1),g.wdm_site_mm2),
       'raw_lane_demux_sum_mux_and_weight_tone_bank_mux':site(k*int(not tight)+1+2*loops+2*int(stored),g.wdm_site_mm2),
       'pre_register_selected_lane_drops':site(l*k*int(tight),g.filter_site_mm2),
       'raw_selected_bands_native_output_and_stored_modes':site(l+1+l*loops+l*int(stored),g.filter_site_mm2),
       'branch_and_pump_carrier_trims':site(regs+l*loops+l*int(stored),g.registration_site_mm2/3),
       'fan_and_sum_couplers':site((l+1)*(k-1),g.tree_site_mm2/7),
       'fixed_coherent_couplers':site(loops+int(stored and not switch_fill),g.local_coupler_site_mm2),
       'read_tone_cold_full_cross_electrode':site(int(stored and switch_fill),g.gate_length_mm*g.gate_site_width_mm),
       'guard_monitors_terminations':site(1,g.monitor_dump_guard_site_mm2)}
    def rail(q,length):return dict(copies=q,mm_each=length,all_sites_mm2=q*delay_site(length,g.delay_track_pitch_mm,g.delay_inner_radius_mm))
    path=cs['roundtrip_ps']*mm-g.nonlinear_length_mm-(1 if shared_ring_switch else 2)*g.gate_length_mm
    delays=dict(native=rail(k,path),idler=rail(k,path-40/n*mm))
    if shared_ring_switch:
        delays['idler_pickup_timing_compensation']=rail(k,40/n*mm)
    frame=period*mm-g.nonlinear_length_mm-3
    if stored:delays['read_tone_store']=rail(1,frame)
    if coherent:delays['weight_stores']=rail(k,frame-g.gate_length_mm)
    for v in range(regs):
        shift=(v+1)%regs*40/regs
        delays[f'lane_register_or_bypass_{v}']=rail(1,(40+2*shift)*mm if shift else 40*mm+2*g.gate_length_mm)
    dev=sum(x['all_sites_mm2'] for x in devices.values());dl=sum(x['all_sites_mm2'] for x in delays.values())
    ledger=dict(devices=devices,passive_delays=delays,device_sites_mm2=dev,passive_delay_sites_mm2=dl,
                access_routing_and_separation_mm2=(dev+dl)*(g.routing_multiplier-1),
                photonic_allocation_including_bare_gain_dies_mm2=(dev+dl)*g.routing_multiplier)
    return dict(**assess_floorplan(ledger),ledger=ledger,sfg_calendar=cs)


class TwoTone:
    def __init__(self,s,angle,return_db,stored,switch_fill=False):
        self.s=s;self.angle=angle;self.switch_fill=switch_fill
        self.charge=0.;self.time=0;self.stored=stored
        self.r=10**(-return_db/20) if stored else 0.
        self.indices=np.array([0,s.band_offset])
        # Prevent high temporal harmonics from folding back onto the desired native band.
        self.ns=96*s.n
        self.past=None; self.cold=0.;self.spurious=0.;self.total=0.
    def apply(self,raw):
        s=self.s
        target=np.full(2,-self.angle/(COUPLING*sqrt(s.sl)),dtype=complex)
        fb=self.r
        if self.past is None:
            drive=target if self.switch_fill else target/sqrt(1-fb*fb);coeff=np.tile(target,(len(raw),1))
        else:
            drive=target*(1-fb*self.r)/sqrt(1-fb*fb)
            coeff=fb*self.r*self.past+drive*sqrt(1-fb*fb)
        self.charge+=float(np.sum(abs(drive)**2))*PUMP_PHOTON_FJ/1000
        self.time+=1
        p=np.zeros((len(raw),self.ns),complex);p[:,self.indices]=coeff
        idler=np.zeros_like(p)
        for j,m in enumerate(self.indices):idler[:,m:m+s.n]=raw[:,j]
        p=np.fft.ifft(p,axis=1)*self.ns
        cur=np.fft.ifft(idler,axis=1)*self.ns
        zero=np.zeros_like(cur)
        native,_=depleted(zero,p,cur,s.sl,16)
        pump,_=depleted(p,zero,cur,s.sl,16)
        self.past=(np.fft.fft(pump,axis=1)/self.ns)[:,self.indices]
        full=np.fft.fft(native,axis=1)/self.ns
        capture=getattr(s,'output_filter_probe',None)
        if capture is not None:
            capture(full)
        self.total+=float(np.sum(abs(full)**2));self.spurious+=float(np.sum(abs(full[:,s.n:])**2))
        return full[:,:s.n]*10**(-.3/20)


class Fold(CompactStage):
    def __init__(self,*args,angle,tone_loss,store,switch_fill=False,tight=False,**kwargs):
        self.angle=angle;self.tone_loss=tone_loss;self.store=store;self.switch_fill=switch_fill
        phi=np.exp(2j*np.pi*np.arange(128)/128);z=1.+phi
        # Exact periodic 2-tone linearized transfer with all cross conversion products.
        rotation=angle*np.conj(z)*np.sinc(angle*abs(z)/np.pi)
        coeff=np.array([np.real(np.mean(rotation)),np.real(np.mean(phi*rotation))])*10**(-.3/20)
        self.coeff=coeff
        from functools import partial
        n=len(args[0])
        super().__init__(*args,program_layout=partial(masks,tight=tight),band_stride=2*n if tight else None,
                         terminal_response=lambda s:(np.ones(2)*angle,coeff,0),**kwargs)
    def reset(self):
        # CompactStage's loop-DFG setup is specific to its one-band transfer.
        from integrated_native import Stage
        Stage.reset(self); self.term=TwoTone(self,self.angle,self.tone_loss,self.store,self.switch_fill)
    def before(self,x,fresh=False):
        from integrated_native import Stage
        return Stage.before(self,x,fresh)


def run(a,output_filter_probe=None):
    n,k=a.width,a.branches;l=2;h=n//(k*l);assert n% (k*l)==0
    tight=getattr(a,'tight',False)
    if ((4 if tight else 5)*n-2)*.025>6.5: raise ValueError('Pump comb exceeds source span')
    single=getattr(a,'shared_ring_switch',False)
    ref=geometry(n,k,a.period,a.coupler>0,a.store,'nominal',a.switch_fill,tight,single); stages=[]
    ends=[((b+1)*h)%n for b in range(k*l)]
    win=field_windows(1.5,.03,40.,samples=20*n,width=n,ends=ends)
    win[-1]=np.ones_like(win[-1]);win*=10**(-.3/20) # extra broadband lane separation and combining
    win=win.reshape(k,l,20*n)
    def factory(*args,**kwargs):
        s=Fold(*args,angle=a.angle,tone_loss=a.tone_loss,store=a.store,switch_fill=a.switch_fill,tight=tight,return_coeff=a.coupler,
               weight_loss=a.weight_loss,vector_period_ps=a.period,branch_window_transmission=win,shared_ring_switch=single,**kwargs)
        s.output_filter_probe=output_filter_probe
        stages.append(s);return s
    rng=np.random.default_rng(45061)
    w=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n));w/=np.linalg.norm(w,axis=1,keepdims=True)
    ideal,_,_=flow(masks(w,k,l,1.,a.slope,tight=tight),np.eye(n),1.,a.slope,np.ones(l),1.,'weak',guard=False,up=20,band_stride=2*n if tight else None)
    np.testing.assert_allclose(ideal.T,w,atol=1e-11)
    r=case(n,k,l,1,a.gain,a.brightness,a.slope,.7,.03,40.,.03,a.seed,'dense',30.,30.,3.01,True,
        versions='fresh' if a.fresh else 'same',calls=a.calls,streams=3,gain_margin_db=a.margins,
        probe_profile=a.inputs,stage_factory=factory)
    r['terminal_visits']=1
    r['terminal_calendar']=dict(depth=1,signal_recirculation=False,vector_issue_ps=a.period,pump_histories=int(a.store),fixed_read_tones=2)
    return dict(params=vars(a)|{'out':str(a.out)},area_mm2=ref['area_mm2'],floorplan=ref,
          sensitivity={g:geometry(n,k,a.period,a.coupler>0,a.store,g,a.switch_fill,tight,single)['area_mm2'] for g in GEOMETRIES},
          basis_error=float(np.max(abs(ideal.T-w))),two_tone_weak_coefficients=stages[-1].coeff.tolist(),
          omitted_native_sideband_power_fractions=[s.term.spurious/s.term.total for s in stages[-2:]],
          core_fj_mac=r['actual_each_stage_fj'],rms=r['native_two_stage_weighted_rms'],
          gain_db=min(q[0] for q in r['each_stage_heldout_gain_db_quantiles']),raw=r,
          scope='Two equal read tones overlap both idler bands. Three-wave nonlinear propagation in retarded time includes all cross products of the two tones into native sidebands. Center N terms leave; two read tones are filtered and may recirculate. Charged fixed-coupler cold loss. Conditional on specified phase matching, isolated windows, band filters, common group delay and usable bandwidth; thermal, driver bias, calibration and unmodeled nonlinear paths omitted.')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--width',type=int,default=48);p.add_argument('--branches',type=int,default=2)
    p.add_argument('--period',type=float,default=1000.);p.add_argument('--angle',type=float,default=.7);p.add_argument('--tone-loss',type=float,default=.8);p.add_argument('--store',action='store_true')
    p.add_argument('--tight',action='store_true');p.add_argument('--switch-fill',action='store_true');p.add_argument('--coupler',type=float,default=.7);p.add_argument('--weight-loss',type=float,default=.3)
    p.add_argument('--gain',type=float,default=25.);p.add_argument('--brightness',type=float,default=140000);p.add_argument('--slope',type=float,default=4.)
    p.add_argument('--calls',type=int,default=17);p.add_argument('--seed',type=int,default=101)
    p.add_argument('--margins',nargs=2,type=float,default=[.14,.21]);p.add_argument('--fresh',action='store_true')
    p.add_argument('--inputs',default=None);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();v=run(a);a.out.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');print([v[k] for k in ('area_mm2','core_fj_mac','rms','gain_db')])
