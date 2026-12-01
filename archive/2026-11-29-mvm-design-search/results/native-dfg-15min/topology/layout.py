"""Nominal topology-only floorplan and analytic intermodal phase-matching gates."""
import json
import sys
from math import pi
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'results/multiplier-3h/post-window-width'))
from fourier64_footprint import GEOMETRIES, C_MM_PS, GROUP_INDEX, delay_site


def area(geometry):
    g=GEOMETRIES[geometry]
    guide=g.nonlinear_length_mm
    gate=g.gate_length_mm
    to_mm=C_MM_PS/GROUP_INDEX
    period=1200.
    rtt=1000./3
    devices={}
    def site(name,cnt,size):
        devices[name]=dict(count=cnt,each_mm2=size,mm2=cnt*size)
    site('PPLN_common_idler_guides',2,guide*g.nonlinear_site_width_mm)
    site('data_add_and_drop_per_four_rails',8,gate*g.gate_site_width_mm)
    site('idler_add_and_drop_per_two_rails',4,gate*g.gate_site_width_mm)
    site('weight_dynamic_fill_and_flush',4,gate*g.gate_site_width_mm)
    site('double_signal_packet_generator_gate',1,gate*g.gate_site_width_mm)
    site('high_low_color_separators',4,g.wdm_site_mm2)
    site('two_wavelength_mode_mux_and_demux',8,g.filter_site_mm2)
    site('native_idler_spatial_to_native_port_and_select',2,g.filter_site_mm2)
    site('weight_and_output_bandpass_filters',5,g.filter_site_mm2)
    site('signal_gain_die',1,g.soa_site_mm2)
    site('phase_trims_signal_idler_pump',10,g.registration_site_mm2/3)
    site('input_split_output_combine_and_packet_couplers',6,g.tree_site_mm2/7)
    site('return_couplers',4,g.local_coupler_site_mm2)
    site('monitors_and_termination',1,g.monitor_dump_guard_site_mm2)
    delays={}
    def delay(name,cnt,length):
        delays[name]=dict(count=cnt,length_each_mm=length,mm2=cnt*delay_site(length,g.delay_track_pitch_mm,g.delay_inner_radius_mm))
    delay('four_data_returns',4,rtt*to_mm-guide-2*gate)
    delay('two_idler_returns',2,(rtt-.625)*to_mm-guide-2*gate)
    delay('four_pump_program_packet_trains',4,period*to_mm-guide-gate-3)
    delay('one_input_packet_duplicate',1,40*to_mm)
    for ps in (10,20,30):
        delay(f'input_static_{ps}ps',1,ps*to_mm)
    devices_total=sum(x['mm2'] for x in devices.values())
    delays_total=sum(x['mm2'] for x in delays.values())
    return dict(geometry=geometry,devices=devices,delays=delays,devices_mm2=devices_total,
                delays_mm2=delays_total,access_separation_mm2=(g.routing_multiplier-1)*(devices_total+delays_total),
                total_mm2=g.routing_multiplier*(devices_total+delays_total),
                area_per_8_unmeasured_modal_router_mm2=g.filter_site_mm2)


def mismatch():
    # sinc^2(dk L/2)=.5 for 1.39156. Require each desired pair with one grating.
    l=.005
    dk=2*1.391557/l
    # rectangular j,k∈[-.7875,.7875] THz; first-order mismatch sum of
    # signed pump–data and pump–idler group index mismatches at the corners.
    halfspan=63*.025/2*1e12
    ngsum=dk*299792458/(2*pi*halfspan)
    return dict(length_mm=l*1000,half_power_absolute_dk_per_m=dk,
            group_index_mismatch_sum_half_power=ngsum,
            necessary_difference_of_desired_dk_per_m=2*dk,
            nominal_full_grid_64x64=True,span_ghz_weight=3150,span_ghz_native=1575,
            half_power_test='abs(dk)*L/2 <= 1.3916 at both desired branches on each (k,j). '
             'First-order centered upper bound (zero center mismatch): '
             'abs(ng_p-ng_data)+abs(ng_p-ng_idler)<=reported mismatch sum. '
             'This is a bandwidth gate only, not a precision guarantee; complex phase ripple matters.')


if __name__=='__main__':
    families=[area(s) for s in ('compact','nominal','loose')]
    result=dict(geometry_proxy=True,description='Separate ring rails with shared nonlinear medium. Two independent pump/data modes in each '
        'guide and one selected mode-converted output per guide. Source, package, TEC and CMOS excluded. '
        'Eight modal interfaces are allocated one archived filter site each with no measured PDK component.',
        issue_ghz=1/1.2,active_visit_packet_ps=49.375,settling_ps=12.,calendar_net_slack_ps=1200/18-49.375-12,
        charged_waveguide_teeth_per_visit=dict(weight_per_mode=127,weight_modes_per_guide=2,
            weight_spatial_frequency_controls_per_guide=254,independent_weight_controls_across_chip=508),
        floorplans=families,hardware_falsifier=mismatch())
    (HERE/'layout.json').write_text(json.dumps(result,indent=2)+'\n')
