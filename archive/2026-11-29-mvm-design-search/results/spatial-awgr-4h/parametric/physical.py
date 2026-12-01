"""Dimension the pump and data return paths and observe both the native word and its guards."""
from dataclasses import asdict,replace
import math
from importlib.util import module_from_spec,spec_from_file_location
import numpy as np
from serial_pump import Chain,SerialPump,run_chain
from restorer import HERE,Config,OPA,UnfilteredPump,run,site_prices
from electrical import gate_schedule
from weak import layout

_spec=spec_from_file_location('native_wdm_floorplan',HERE.parent/'modes/audit.py')
_floorplan=module_from_spec(_spec)
_spec.loader.exec_module(_floorplan)
floorplan,optical_calendar=_floorplan.floorplan,_floorplan.optical_calendar
delay_area,V_MM_PER_PS=_floorplan.delay_area,_floorplan.V_MM_PER_PS

class ObservePort:
    def encode(self,x):
        z=super().encode(x);self.last_reference=z;return z
    def amplify(self,x,state,rng):
        result=super().amplify(x,state,rng)
        z,clean,*_=result;ref=getattr(self,'last_reference',None)
        if z is None or ref is None or z.shape!=ref.shape:return result
        if not hasattr(self,'samples'):self.samples=[]
        norm=np.vdot(ref,ref).real;diff=z-ref
        inside=np.sum(abs(diff[...,self.sl])**2);full=np.vdot(diff,diff).real
        wings=np.sum(abs(clean[...,:self.fs])**2)+np.sum(abs(clean[...,2*self.fs:])**2)
        self.samples.append((norm,inside,full,wings))
        return result

class ObservedOPA(ObservePort,UnfilteredPump):
    pass

class ObservedSerial(ObservePort,SerialPump):
    pass

def geometry(c,o,ch):
    d=asdict(c);clock=optical_calendar(d);f=floorplan(d);p=site_prices();g=ch.group if ch else 1
    groups=c.modes//g;length=[o.length_mm*(ch.length_ratio**i if ch else 1.) for i in range(g)]
    w=sum(length);link=ch.link_mm if ch else .5
    ds=sum(max(0.,delay_area(w-L+(g-1)*link,1)) for L in length) if g>1 else 0.
    # The baseline egress filter, monitor and native mode converter are present
    # on the powered-OPA floorplan. Only its SOA site is removed.
    extra=dict(removed_SOAs=-c.modes*p['gain_die'],restoring_PPLN=groups*w/5*p['ppln'],
         high_band_add_drop=2*c.modes*p['triplexer'],input_prefilters=c.modes*o.terminal_filter_area_mm2 if o.prefilter_kind!='none' else 0.,
         common_pump_landings=2*groups*.0381,extra_edge_fanout=.75*(.1+.127*(2*groups-1)),
         pump_phase_trims=groups*2*.06,data_and_high_guide_access=(2*c.modes+groups)*.11*1.2,
         series_data_deskew_spirals_mm2=groups*ds,series_high_links_mm2=groups*(g-1)*link*.11)
    issue_ps=1000/layout(d)['rate_gvec_s']
    high_flight=(w+(g-1)*link+2.4)/V_MM_PER_PS
    return dict(base_occupied_optical_mm2=f['nominal_occupied_optical_mm2'],
         extra_occupied_mm2=extra,combined_occupied_optical_mm2=f['nominal_occupied_optical_mm2']+sum(extra.values()),
         base_signal_flight_margin_mm=f['shortest_signal_free_mm'],base_idler_flight_margin_mm=f['shortest_idler_free_mm'],
         interleaving_safe=bool(clock['pass_signal_packet'] and clock['pass_idler_packet']),positive_MVM_flight=bool(f['positive_flight']),
         restoration_high_onchip_flight_ps=high_flight,pump_loop_period_ps=issue_ps,external_fiber_length_m=(issue_ps-high_flight)*.00020,
         positive_pump_flight=bool(issue_ps>=high_flight),physical_restorers=c.modes,independent_restoration_pump_reservoirs=groups,
         optical_mask_placement_complete=False)

def legalize(c,o,ch):
    for slot in range(int(math.ceil(c.slot_ps/5)*5),401,5):
        z=replace(c,slot_ps=float(slot));g=geometry(z,o,ch)
        if g['base_signal_flight_margin_mm']>=.15 and g['base_idler_flight_margin_mm']>=.15 and g['interleaving_safe'] and g['positive_pump_flight']:return z,g
    raise ValueError('No positive clock under 400 ps per visit')

def physical_replay(c,o,ch,seed,calls,streams=1,kind='dense',shutter=None):
    c,geo=legalize(c,o,ch);engines=[]
    def make(*args,**kw):
        if shutter:
            from gated import GatedOPA,GatedSerial
            sim=(GatedSerial if ch else GatedOPA)(*args,**kw,shutter=shutter)
        else:sim=(ObservedSerial if ch else ObservedOPA)(*args,**kw)
        engines.append(sim);return sim
    r=run_chain(c,o,ch,seed,calls,streams,kind,engine=make) if ch else run(c,o,seed,calls,streams,kind,engine=make)
    if 'stages' not in r:return r
    n=c.modes*c.teeth;gate=gate_schedule(asdict(c));cost=gate['equivalent_device_ps_linear_ramps']/50
    extra_pulses=0
    if shutter and shutter.active:
        extra_area=.25*shutter.length_mm*c.modes
        geo['extra_occupied_mm2']['post_restoring_shutters']=extra_area
        geo['combined_occupied_optical_mm2']+=extra_area
        cost+=c.modes*(1000/c.spacing_ghz+2*shutter.pad_ps-4*shutter.edge_ps/3)/50
        r['shutter']=asdict(shutter);extra_pulses=c.modes
    for s,sim in zip(r['stages'],engines):
        denom,inside,full,wings=np.sum(sim.samples[-calls:],axis=0)
        if abs(math.sqrt(inside/denom)-s['full_rms'])>1e-8:raise ValueError('Independent aperture diagnostic disagrees.')
        s.update(entire_3T_rms=math.sqrt(full/denom),clean_temporal_spill_over_target=wings/denom,
                 gate_pj_1V=cost,core_and_1V_gates_fj=(s['pj_vector']+cost)*1000/n**2,
                 remaining_clock_lock_sources_mw=(.01*n**2-s['pj_vector']-cost)*r['rate_gvec_s'])
    r.update(physical_layout=geo,gate_pulses_per_vector=gate['device_pulses']+extra_pulses)
    return r
