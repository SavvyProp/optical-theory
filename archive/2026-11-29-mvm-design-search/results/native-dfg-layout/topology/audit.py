"""Audit the two-exchange-switch topology and the delay at fixed clock.

The site's old delay enclosures remain here for a like-for-like comparison.
Placement and waveguide bend geometry are handled by the companion floorplan.
Only the Python standard library is needed to produce the audit JSON.
"""
import json
import math
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
B = 4
N = 64
C_MM_PS = 0.299792458
NG = 2.2
PITCH = 0.015
RADIUS = 0.25
BASE_KEY = '4x1_scalar_1200_low_confinement_780_proxy_resident_cowound'


def enclosure(length):
    return 4*(RADIUS**2 + PITCH*length/math.pi)


def calendar():
    # Time unit equals the interval between populated clock-grid phases.
    # Each vector occupies 16 phases; following phases clear residuals.
    grid = 18
    lap = 5
    h = 16
    raw = []
    cells = set()
    for vec in range(40):
        for visit in range(grid):
            t = vec*grid + visit*lap
            assert t not in cells
            cells.add(t)
            raw.append((t, vec, visit))
    history = {}
    last_visits = []
    for t, vec, visit in sorted(raw):
        chain = t % lap
        if visit == 0:
            if chain in history:
                assert history[chain] == (vec-lap,grid-1)
        else:
            assert history[chain] == (vec,visit-1)
        history[chain] = (vec,visit)
        if visit == h-1:
            last_visits.append(vec)
    assert sorted(last_visits) == list(range(40))
    row = []
    for v in range(grid):
        row.append(dict(visit=v, phase=(v*lap)%grid,
            data_gate=('inject' if v == 0 else 'circulate' if v < h else 'dump'),
            pump=('mask' if v<h else 'dark'),
            idler_gate=('accumulate' if v<h-1 else 'release' if v==h-1 else 'dump_again')))
    residual={}
    for er in (20,30,40):
        leak=10**(-er/20)
        # Switch-only carryover through dark slots. The reference is the optical
        # field leaving its final active interaction. The idler gate leaks once
        # during release and twice during two dark slots. The data encounters
        # both dark dumps and then the next cross-state injection.
        residual[er] = leak**(grid-h+1)
    return dict(grid=grid, visits=h, clearing_slots=grid-h, lap_ps=1200*lap/grid,
        issue_ps=1200, minimum_arrival_spacing_ps=1200/grid,
        guarded_active_width_ps=40+(h-1)*40/N,
        minimum_spacing_minus_guard_and_12ps_switch_ps=1200/grid-40-(h-1)*40/N-12,
        conservative_clearance_slack_ps=1200/grid-40-grid*40/N-12,
        vectors_checked=40, unique_gate_events=len(cells), chronological_row=row,
        old_field_passive_carryover_relative_to_final_field=residual)


def registers():
    mm = C_MM_PS/NG
    registers = []
    for j in range(B):
        shift=Fraction(j*40,B)
        if j:
            # Per-sample indexing for the actual positive spectral phase
            # convention in loaded/study.py: field u[t+s] appears at t.
            short=40-shift
            long=80-shift
            out = {}
            for sample in range(640):
                t=Fraction(sample,16)
                delay=(long if t<shift else short)
                out[t+delay]=t
            assert all(out[40+Fraction(i,16)]==(Fraction(i,16)+shift)%40 for i in range(640))
            registers.append(dict(cyclic_advance_ps=float(shift), switch_sites=2,
                passive_arm_lengths_mm=[mm*float(short),mm*float(long)],
                passive_arm_delays_ps=[float(short),float(long)]))
        else:
            registers.append(dict(cyclic_advance_ps=0, switch_sites=0,
                passive_arm_lengths_mm=[mm*40+2*4],passive_arm_delays_ps=[40+8/mm]))
    return registers


def main():
    with (ROOT/'results/native-dfg-15min/area/ledgers.json').open() as f:
        archived=json.load(f)[BASE_KEY]
    ledger=archived['ledger']
    gate=ledger['devices']['data_and_idler_ring_gates']
    mm=C_MM_PS/NG
    guard=40*mm
    short_guard=.3+math.pi*.325
    long_guard=short_guard+guard
    guard_addition=1.+enclosure(short_guard)+enclosure(long_guard)
    corrected=archived['area_mm2']+1.3*guard_addition
    extra_native_mm=4.0
    more_native_area=8*(enclosure(35+extra_native_mm)-enclosure(35))
    saved_device=(gate['count']-2*B)*gate['site_mm2_each']
    optimized=corrected+1.3*(more_native_area-saved_device)
    t=calendar()
    rail=[]
    for gates in (2,1):
        for native in ('data','idler'):
            full=mm*(t['lap_ps']-(0.625 if native=='idler' else 0))
            budget=full-5-4*gates
            rail.append(dict(stream=native,gate_sites_per_ring=gates,total_time_length_mm=full,
                 remaining_after_guide_and_gates_mm=budget,
                 residual_spiral_mm_if_each_of_two_wdms_0p5mm_two_psrs_0p4mm=budget-1.8))
    result=dict(raw_archive_area_mm2=archived['area_mm2'],archived_sites=ledger['device_sites_mm2'],
        corrected_two_switch_guard=dict(differential_mm=guard,short_mm=short_guard,long_mm=long_guard,
            additional_switches=1,extra_gate_and_independent_arm_sites_mm2=guard_addition),
        baseline_with_two_switch_guard_proxy_mm2=corrected,old_gate_count=28,
        corrected_baseline_gate_count=29,optimized_gate_count=21,
        raw_sites_saved_mm2=saved_device, extra_native_delay_mm_per_return=extra_native_mm,
        extra_native_delay_enclosures_mm2=more_native_area,
        area_with_original_spiral_enclosure_method_mm2=optimized,
        gross_area_saved_vs_corrected_baseline_mm2=corrected-optimized,
        loop_flight_examples=rail,registers=registers(),schedule=t,
        gate_devices_assumed=dict(gate_length_mm=4,gate_width_mm=.25,gate_loss_db=.03,extinction_db=40),
        raw_net_lap_reduction_db_if_new_native_delay_is_0p03db_cm=.03-10*math.log10(1-1e-4)-.03*4/10)
    (HERE/'exchange.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
