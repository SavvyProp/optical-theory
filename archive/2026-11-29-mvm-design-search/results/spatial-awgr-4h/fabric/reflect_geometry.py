"""Part, flight and electrical-load inventory for the polarization-selective fold.

Shared two-mode register and polarization-independent timed exchange are design
projections. A second tier retains a double electro-optic footprint, and
higher coupling/landing losses are separately exercised in loaded waveforms.
"""
from bank_geometry import audit,bundle_area,V_MM_PER_PS

def geometry(h,m,d,g,pitch,clock,gate,streams,tech='experimental-proxy',gate_model='dual-mode',fit_guard=0):
    q=audit(h,m,d,g,pitch,clock,gate,streams,tech,fit_guard=fit_guard)
    if q is None:return None
    B=h*m;T=1000/pitch;V=B*d
    if B%2 or (h%2 and h!=1):return None
    site=dict(q['sites'])
    for k in ['pump_and_mode_couplers','local_signal_exchange','local_idler_exchange','signal_time_registers','idler_time_registers','local_register_trims']:del site[k]
    site['pump_add_drop_structures']=2*B*.35
    site['conditional_2x2_mode_selectors']=B/2*.13
    site['paired_adjacent_return_routing']=B*.13
    site['hybrid_dual_mode_transitions']=2*B*.10
    site['dual_mode_timed_exchanges']=B*gate*.25*(1. if gate_model=='dual-mode' else 2.)
    site['two_static_modal_phases']=2*B*.06
    site['terminal_mode_filter_rotation']=h*(.20+.22)
    # Occupied time includes the same 5 mm nonlinear region and one common
    # gated device. Optical flight through couplers, tapers and local turns is
    # deducted before spending width and bend area on the remaining spiral.
    common_length=clock*V_MM_PER_PS-(5+gate+1.2+.6+.8+1.6)
    if common_length<0:return None
    site['shared_two_mode_time_registers']=bundle_area(common_length,B)
    area=sum(site.values());tops=q['useful_TOPS'];pulses=2*B+2*h;n=h*m*m*d
    on_ps=2*B*(T+q['max_accumulated_relative_walk_ps'])+2*h*T
    loads=B+2*h
    if gate_model!='dual-mode':pulses=4*B+2*h;on_ps+=2*B*T;loads+=B
    from math import floor
    return {**q,'sites':site,'area_mm2':area,'intrinsic_TOPS_per_mm2':tops/area,
        'installed_TOPS_50':floor(50/area)*tops,'installed_TOPS_100':floor(100/area)*tops,
        'conditional_router_sites':B//2,'static_coherent_phase_trims':2*B,'dual_mode_registers':B,
        'clock_route':'single-pair-conditional plus common reversal','conditional_traversals_per_vector':B*(V-1),
        'active_optical_MAC_per_guide_transit':q['useful_MAC_per_active_transit'],'dual_gate_model':gate_model,
        'fast_control_loads':loads,'complete_control_windows_per_vector':pulses,'edges_per_vector':2*pulses,
        'sum_gate_on_ps_per_vector':on_ps,'added_fj_per_MAC_0p1_pJ_pulse':100*pulses/n**2,
        'added_fj_per_MAC_1V_50ohm':1000*on_ps/(50*n**2),'shared_delay_length_mm_per_site':common_length,
        'required_effective_delta_ng_over_total_optical_path':.299792458*T/n/(clock*V_MM_PER_PS)}
