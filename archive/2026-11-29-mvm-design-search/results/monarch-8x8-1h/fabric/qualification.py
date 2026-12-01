"""Feasible issue clocks, partial-sorter sites, control loads and pump interface bounds."""

import csv
from itertools import product
from math import gcd, log2
from pathlib import Path

from footprint import V_MM_PER_PS, write


HERE=Path(__file__).resolve().parent


def schedule(nvisits,lap,streams,clears,width,edge):
    cycle=nvisits+clears; slot=lap/streams
    regular=gcd(cycle,streams)==1
    if regular:
        slots=[(j*cycle+k*streams)%(cycle*streams) for j in range(streams) for k in range(cycle)]
        assert len(slots)==len(set(slots))
    return dict(visits=nvisits,lap_ps=lap,streams=streams,clearing_phases=clears,
                native_signal_guarded_ps=width,edge_10_90_ps=edge,available_switch_gap_ps=slot-width,
                fits_10_90_edge_only=slot-width>=edge,uniform_schedule_feasible=regular,
                issue_ps=cycle*slot,conditional_gvec_s=1000/(cycle*slot),
                conditional_tops=8192/(cycle*slot),guide_start_latency_ps=(nvisits-1)*lap)


def control(n, r, volts, pulse_ps, core_fj, gvec):
    # ps * V² / Ohm = pJ. This is power delivered at the load.
    pulse_pj=pulse_ps*volts**2/r
    dynamic=1000*n*pulse_pj/4096
    return dict(independently_terminated_pulses=n,termination_ohm=r,voltage_at_load=volts,
                equivalent_square_duration_ps=pulse_ps,assumed_core_fj=core_fj,gvec_s=gvec,
                termination_pj_per_pulse=pulse_pj,termination_fj_per_mac=dynamic,
                core_plus_termination_fj=core_fj+dynamic,
                margin_for_other_controls_mw=(10-core_fj-dynamic)*4.096*gvec)


def partial():
    rows=[]
    with (HERE/'delay-star-area.csv').open() as f:
        base_rows=[r for r in csv.DictReader(f) if r['mode']=='signal-delay long packet']
    for base in base_rows:
        for g in (1,2,4,8):
            # Each of the seven nodes includes one splitter. Each of the g-1
            # sorting MZIs adds a recombiner and one phase trim. Asymmetric
            # arm lengths across all three levels sum to 3T/2 (=60 ps).
            # This substitution is a projection for a binary-tree frontend.
            num=7+(g-1)
            area=float(base['dedicated_mm2'])-4.76+num*(.6/7)+(g-1)*.06+60*V_MM_PER_PS*.1
            rows.append(dict(lap_ps=base['lap_ps'],gate_mm=base['gate_mm'],bundle=base['bundled'],
                       sorter_ports=g,data_teeth_per_rail=64//g,fixed_MMI_sites=num,
                       phase_trim_count=g-1,conditional_tree_site_mm2=area,
                       per_path_couplers=3+int(log2(g)),center_tree_excess_db_proxy=(3+log2(g))*.4,
                       fiber_landings_at_200um_depth_mm2=16*.127*.2,
                       fiber_landings_at_400um_depth_mm2=16*.127*.4,
                       reserved_fiber_pitch_um=127))
    return rows


if __name__=='__main__':
    write('qualified-clocks.csv',[schedule(*a) for a in product((8,9),(100,120,150,160,180,200,240,333.333333),
          (1,2,3,4),(0,1,2,3),(40,44.375,22.1875),(10,33,80,160))])
    write('control-load.csv',[control(n,50,v,d,c,rate) for n,v,d,c,rate in product(
          (4,18,20),(.5,1.,2.2,4.),(20.,40.,44.375),(6.,8.,9.),(.833,1.,1.389))])
    write('partial-sorter-area.csv',partial())
