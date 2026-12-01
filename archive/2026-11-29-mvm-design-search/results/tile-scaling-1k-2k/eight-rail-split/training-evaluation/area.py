"""Conditional occupied-PIC estimate of the two-guide read/write component schematic.

From this directory run python area.py in a NumPy/SciPy environment. The prior
simulation's geometry and routed-delay functions are the area references.
"""
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SPLIT = HERE.parent
ROOT = HERE.parents[3]
PARAMETRIC = ROOT / 'results/spatial-awgr-4h/parametric'
sys.path.insert(0, str(PARAMETRIC))
from stationary_opa import OPA, audit
from stationary_geometry import geometry
from bank_geometry import bundle_area, V_MM_PER_PS

PITCH = 24.0
F = 132
FAST_MM = 9.0
GATE_WIDTH = .25
LANDING = .0381
FACET_PITCH = .127
SPLITTER = .60 / 7
GROUPS = json.loads((PARAMETRIC / 'size-refine-96-fixed.json').read_text())
RF = json.loads((SPLIT / 'rf9-selected-heldout-L2.json').read_text())
RESTORER = replace(OPA(**GROUPS['o']), length_mm=RF['options']['opa_length'])


def prior(rails, clock):
    """Keep the archive's cyclic guard, filters, terminal shutter, OPA and external pump lands."""
    geo = geometry(rails, 2, F, 2, PITCH, clock, FAST_MM, 1)
    layout = audit(geo, RESTORER, None)
    return geo, layout


def area(rails, selector_mm, clock, *, write=True, soa=False, independent_delays=False, guide_mm=5.0):
    geo, layout = prior(rails, clock)
    branches = 2 * rails**2
    fanin = 2 * rails
    laps = clock * V_MM_PER_PS
    # The archive's SEPARATE-mode bank_geometry.audit allocates 5 mm PPLN,
    # 1.8 mm total loaded access couplers and 3 mm additional bends/access.
    # Put the full frame selector inside the partial-result loop. SOA length
    # is an assumed equivalent native-flight mm; its actual group index matters.
    common = guide_mm + 1.8 + 3 + FAST_MM + (1.5 if soa else 0)
    walk = V_MM_PER_PS * 1000 / (F * PITCH)
    free_input = laps + walk - common
    free_partial = laps - common - (selector_mm if write else 0)
    flight = dict(clock_ps=clock, matrix_guide_mm=guide_mm, native_equivalent_lap_mm=laps, input_margin_mm=free_input,
                  partial_margin_mm=free_partial, minimum_partial_lap_ps=(laps-free_partial)/V_MM_PER_PS,
                  margin_meaning='Remaining passive delay after the named optics and 3 mm bend/access reserve; routing is not closed.')
    if min(free_partial, free_input) < 0:
        return dict(feasible_length=False, flight=flight)
    sites = dict(geo['sites'])
    sites['nonlinear_guides'] = branches * .25 * guide_mm
    del sites['hybrid_two_mode_transitions'], sites['common_timed_exchange'], sites['common_delay_register']
    sites.update(layout['restoration_components_mm2'])
    # The archive initially prices a terminal SOA, then removes it for the OPA.
    sites['native_gain_filter_mode'] += sites.pop('removed_terminal_gain')
    sites.pop('group_data_alignment')
    sites.pop('series_high_links')
    sites['mode_add_drop_couplers'] = 2 * branches * .35
    sites['native_load_and_release_MZIs'] = 2 * branches * FAST_MM * GATE_WIDTH
    # Keep the archived group/carrier allowance and add the other return's carrier trim.
    sites['extra_partial_phase_trim'] = branches * .06
    sites['phase_match_output_sum'] = rails * (fanin - 1) * .06
    register = (lambda length: branches * bundle_area(length, 1)) if independent_delays else (
        lambda length: bundle_area(length, branches))
    sites['input_return_delays'] = register(free_input)
    sites['partial_return_delays'] = register(free_partial)
    if soa:
        sites['optional_loop_gain_dies'] = 2 * branches * .75
    if write:
        sites.update(
            partial_or_error_selectors=branches * selector_mm * GATE_WIDTH,
            pump_read_or_write_selectors=branches * selector_mm * GATE_WIDTH,
            extra_write_pump_landings=branches * LANDING,
            error_fanout_directional_couplers=rails * (fanin - 1) * SPLITTER,
            error_bus_access=rails * (.1 + .015 * fanin) * 1.5,
            write_landing_fanout=rails * (.1 + .015 * fanin) * 1.5,
            input_capture_taps=rails * SPLITTER,
            live_or_replay_MZIs=rails * selector_mm * GATE_WIDTH,
            capture_and_replay_landings=2 * rails * LANDING,
        )
    total = math.fsum(sites.values())
    # X/Y/G are native on-chip interfaces. Only the interfaces accessing external
    # fiber memories and output-OPA pump reservoirs require dedicated edge landings.
    ports = 2 * branches + 2 * rails + (branches + 2 * rails if write else 0)
    counts = dict(matrix_DFG_SFG_guides=branches, terminal_OPA_guides=rails,
                  matrix_pump_add_drop=2*branches, matrix_native_mode_couplers=2*branches,
                  native_load_release_MZIs=2*branches,
                  cyclic_guard_mergers=rails, terminal_shutters=rails,
                  partial_or_error_MZIs=branches if write else 0,
                  pump_read_or_write_MZIs=branches if write else 0,
                  live_or_replay_MZIs=rails if write else 0,
                  optional_loop_SOAs=2*branches if soa else 0,
                  native_loops=2*branches, error_fanout_1_to_2=rails*(fanin-1) if write else 0,
                  standalone_or_shared_interleavers=rails, output_sum_2_to_1=rails*(fanin-1),
                  edge_ports=ports, native_chip_to_chip_interfaces=rails*(3 if write else 2))
    # Site-only hypothetical replication cannot determine useful training TOPS.
    return dict(feasible_length=True, flight=flight, counts=counts, area_mm2=total, sites_mm2=sites,
                sum_of_edge_pitches_mm=ports*FACET_PITCH,
                hypothetical_otherwise_empty_area_replication={str(a): math.floor(a/total) for a in (50,100)})


def main():
    output = dict(units='All areas in mm^2, lengths in mm unless specified.',
                  assumptions={
        'RF_fast': '9 × 0.25 mm per native load, release, input guard merger or output shutter; from the selected 9 mm RF study.',
        'train_selectors': 'Nominal 4 × 0.25 mm for frame-held return/error, pump routing and live/replay MZIs. These can settle between read/write frames. Lengths, including at 770 nm, remain engineering assumptions.',
        'fiber_boundary': 'The drawn on-chip pump read/write selector needs a distinct write egress in addition to pump ingress and read-return egress. All three on-chip lands are charged per matrix guide. Fiber gain, delay, coherent write calibration and conditioning are external. The two extra lands, tap and live/replay selector per input rail cover an assumed external saved-X hold/replay/ramp. G is supplied in native format; error formation and replay energy are outside the PIC area. X/g/y can connect to neighboring on-chip devices. If routed over facets instead, add 0.0381 mm^2 and 0.127 mm of pitch per landing.',
        'technology': 'The branch schematic proposes type-II guides and native-mode combiners. The archived separate passive-mode pricing, 0.35 mm^2 per hybrid mode/pump access, is a site design-in proxy. The archive material L2 trial used a different 0.75 mm same-polarization TE0/TE1 coupon and failed its loaded pump ceiling. Widths, conversion, dispersion and loss for a cross-polarized guide require independent measurement. All length sweeps use effective path group index 2.2; actual type-II group indices require loop retrimming. The 6.5 mm terminal OPA is a distinct component in every length case.',
        'shorter_matrix_guides': 'For each active length, assume 0.25 mm reserved width times actual length, retain both sets of mode/pump couplers, and return freed optical path to passive delays independently in both native loops to maintain 200 ps. This is area only.',
        'shared_array': 'Eight input interleavers and guards, eight 16-input stars, eight error fanout trees and eight terminal OPAs for the array. Two full physical guides per block, each reused in both states.',
        'floor': 'Charged optical sites and dedicated corridor proxies; co-route at most 8 similar returns. The 3 mm of local path can use already reserved site clearance/corridors. No GDS, pad ring, external RF ASIC, or verified thermal/crossing/interposer/escape layout. Arrays may require multiple dies.',
        'planning': 'Non-common delay spools charged individually and illustrative 80% optical packing utilization. This is a sensitivity to routing/clearance and not a fabricated floorplan.',
        'gain': 'Optional loop SOA proxy 0.75 mm^2 each; equivalent optical path assumed 1.5 mm; no amplifier energy, noise or stability credit.',
        'retimer': 'An all-9-mm selector case is separately screened at 200 ps and estimated at 220 ps. A nonnegative length margin alone cannot close the racetrack, modal group delays or switch timing.',
        'sources': ['results/spatial-awgr-4h/fabric/stationary_geometry.py', 'results/spatial-awgr-4h/fabric/bank_geometry.py',
                    'results/spatial-awgr-4h/fabric/interleaved_budget.py','results/spatial-awgr-4h/parametric/stationary_opa.py',
                    'results/multiplier-3h/post-window-width/fourier64-footprint.json',
                    'design/eight-rail-training/cell-128.svg','design/eight-rail-training/cell-update.svg','design/eight-rail-training/array.svg']})
    output['cases'] = {}
    for rails in (1, 8):
        _, old = prior(rails, 200)
        cases = dict(archived_common_return_read_mm2=old['occupied_optical_mm2'])
        if rails==8:
            assert math.isclose(old['occupied_optical_mm2'], RF['area_mm2'], abs_tol=1e-8)
        for label, opts in {
            'separate_read_only': dict(write=False),
            'trainable_nominal': {},
            'trainable_with_gain': dict(soa=True),
            'trainable_separate_spools': dict(independent_delays=True),
        }.items():
            cases[label] = area(rails, 4, 200, **opts)
        cases['guide_length_sensitivity'] = {
            str(length): {
                'packed': area(rails, 4, 200, guide_mm=length),
                'matched_read_only_mm2': area(rails, 4, 200, guide_mm=length, write=False)['area_mm2'],
                'packed_with_optional_loop_SOAs_mm2': area(rails, 4, 200, guide_mm=length, soa=True)['area_mm2'],
                'all_long_at_200ps': area(rails, 9, 200, guide_mm=length),
                'independent_spools_80pct_fill_mm2': area(rails, 4, 200, guide_mm=length, independent_delays=True)['area_mm2'] / .8,
            } for length in (.35, .375, .5, .75, 4., 5.)
        }
        cases['trainable_compact_selectors'] = area(rails, 1.9, 200)
        cases['all_long_200ps'] = area(rails, 9, 200)
        cases['all_long_220ps'] = area(rails, 9, 220)
        nominal = cases['trainable_nominal']['area_mm2']
        cases['write_increment_vs_separate_read_mm2'] = nominal - cases['separate_read_only']['area_mm2']
        cases['planning_at_80pct_fill_mm2'] = cases['trainable_separate_spools']['area_mm2'] / .8
        sites = cases['trainable_nominal']['sites_mm2']
        cases['savings_vs_as_drawn_if_pump_selector_is_in_fiber_mm2'] = sum(
            sites[k] for k in ('pump_read_or_write_selectors', 'extra_write_pump_landings', 'write_landing_fanout'))
        cases['savings_if_external_source_already_supplies_live_and_saved_X_on_same_port_mm2'] = sum(
            sites[k] for k in ('input_capture_taps', 'live_or_replay_MZIs', 'capture_and_replay_landings'))
        cases['matrix_nonlinear_guides_and_OPA_mm2_5mm_reference'] = sites['nonlinear_guides'] + sites['restoring_guides']
        cases['all_fast_and_frame_MZI_sites_mm2'] = sum(sites[k] for k in (
            'native_load_and_release_MZIs','partial_or_error_selectors','pump_read_or_write_selectors',
            'live_or_replay_MZIs','port_copy_timed_merger','native_release_apertures'))
        output['cases'][str(128*rails)] = cases
    (HERE/'area.json').write_text(json.dumps(output, indent=2, allow_nan=False)+'\n')
    for width, rows in output['cases'].items():
        print(width, {k:round(v['area_mm2'] if isinstance(v, dict) else v,2) for k,v in rows.items() if not isinstance(v,dict) or 'area_mm2' in v})
        print('200 ps long MZI budget', rows['all_long_200ps']['flight'])

if __name__ == '__main__':
    main()
