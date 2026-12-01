"""Area, clock, traffic and external energy of all-stationary native bus banks."""
import math
from bank_geometry import schedule,input_macro,V_MM_PER_PS,bundle_area

def geometry(h,L,F,g,pitch,clock,gate,streams,tech='experimental-proxy',gate_model='dual-mode',extra_visits=0,walk_bins=None):
    if L<1 or F%L or g>8 or L%g or L>8:return None
    B=h*h*L;m=h*L;V=F//L+extra_visits;n=h*F;walk=walk_bins or F;T=1000/pitch
    sched=dict(schedule(1,L,1,pitch,clock,streams,native_F=walk,visits=V,final_return=True))
    sched['useful_TOPS']=2*n*n/sched['issue_ps'] if sched['schedule_ok'] else 0.
    macro=input_macro(L,g,pitch,tech);free=clock*V_MM_PER_PS-(5+gate+1.2+.8+1.6)
    if not macro or free<0:return None
    sites=dict(nonlinear_guides=1.25*B,pump_add_drop_structures=2*B*.35,
        hybrid_two_mode_transitions=2*B*.10,common_delay_register=bundle_area(free,B),
        common_timed_exchange=B*gate*.25*(1 if gate_model=='dual-mode' else 2),
        group_and_carrier_phase_trim=B*(.06+.15),
        port_copy_split=h*.60/7,port_copy_timed_merger=h*gate*.25,port_copy_time=bundle_area(T*V_MM_PER_PS,h),
        input_selection_and_residue_delays=h*macro['area'],input_bank_fanout=h*L*(h-1)*.60/7,native_output_star=h*(m-1)*(.60/7),
        native_release_apertures=h*gate*.25,native_gain_filter_mode=h*(.75+.75+.35),
        terminal_mode_rejection_and_rotation=h*(.20+.22),external_pump_landings=2*B*.0381,
        local_guide_access=2*.5*(.1+.015*h),bank_fanout_corridors=2*h*(.1+.015*m)*1.5,
        control_and_monitor=h*1.5)
    area=sum(sites.values());tops=sched['useful_TOPS'];loads=B+2*h;pulses=2*B+2*h;on_ps=2*B*sched['signal_window_ps']+2*h*T
    if gate_model!='dual-mode':loads+=B;pulses+=2*B;on_ps+=2*B*T
    span=2*F-1;rad=lambda v:0 if v==1 else min(8,v)
    return dict(h=h,local_guides_per_bank_pair=L,comb_teeth_per_native_rail=F,n=n,native_buses=h,physical_guides=B,
        aggregate_spatial_independent_native_frequencies=h*F,simultaneous_low_spatial_tooth_slots=h*F,simultaneous_programmed_high_spatial_tooth_slots=B*span,
        independent_directional_pump_masks_per_vector=B*V,total_programmed_high_tooth_slots_per_vector=B*V*span,grid_teeth=span,pump_span_THz=(span-1)*pitch/1000.,
        source_within_archive=span<=516 and (span-1)*pitch<=6500,visits_per_guide=V,total_guide_transits=B*V,MAC_per_guide_transit=n*n/(B*V),extra_visits=extra_visits,walk_bins=walk,independent_tap_columns=L*V,
        dark_clear_visits=B,local_relative_walk_ps=T/walk,relative_walk_length_um=(T/walk)*V_MM_PER_PS*1000,
        local_low_mode_separators_per_visit=0,dual_mode_registers=B,gate_model=gate_model,
        source_sorter_radix=g if g>1 else 0,spatial_bank_fanout_radix=rad(h),broadband_output_combiner_radix=rad(m),
        maximum_physical_AWGR_radix=g if g>1 else 0,physical_wavelength_sorters=h if g>1 else 0,
        facet_pump_ports=2*B,external_data_ports=2*h,SOAs=h,fast_control_loads=loads,complete_control_windows_per_vector=pulses,
        edges_per_vector=2*pulses,sum_gate_on_ps_per_vector=on_ps,added_fj_per_MAC_0p1_pJ_pulse=100*pulses/n**2,
        added_fj_per_MAC_1V_50ohm=1000*on_ps/(50*n**2),added_fj_per_MAC_per_static_mW=sched['issue_ps']/n**2,
        physical_delay_mm_per_guide=free,required_effective_delta_ng= .299792458*T/walk/(clock*V_MM_PER_PS),
        injection_to_extraction_latency_ps=V*clock,final_signal_minus_idler_walk_ps=V*T/walk,
        area_mm2=area,intrinsic_TOPS_per_mm2=tops/area,installed_TOPS_50=math.floor(50/area)*tops,installed_TOPS_100=math.floor(100/area)*tops,
        sites=sites,tech=tech,pitch_GHz=pitch,clock_ps=clock,gate_length_mm=gate,stationary_rate_version=2,**sched)
