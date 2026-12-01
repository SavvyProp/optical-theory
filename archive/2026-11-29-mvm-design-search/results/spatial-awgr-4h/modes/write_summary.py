"""Regenerate the focused human-readable report from the frozen and source-sensitive cases."""
from pathlib import Path
from datetime import datetime,timezone
import json
from weak import HERE
from curated import main as curate
from qualification import read
from portfolio import summary

def fmt(x,d=2):return f'{x:.{d}f}' if isinstance(x,int) or isinstance(x,float) else '—'
def pair(xs,d=2,scale=1):return ' / '.join(fmt(x*scale if x is not None else None,d) for x in xs)
def generate():
    curate();data=json.loads((HERE/'curated-shortlist.json').read_text());w=json.loads((HERE/'weak-status.json').read_text())
    clock=json.loads((HERE/'pacer-status.json').read_text());time=datetime.now(timezone.utc).strftime('%H:%M:%S')
    lines=['# Spatial WDM Fourier–Hankel rings','','Campaign date 28 November 2026 UTC. The full four-hour window runs from 06:09:03 through 10:09:03. The last numerical export is '+time+' UTC.','',
           'The parallel-quadrature design represents a real 256 × 256 matrix on two simultaneous 64-tooth native waveguides. It uses 16 programmable DFG guides, two fixed-tone conjugators and two output amplifiers. Every native input and output uses the same spatial order, carrier grid, quadrature convention and nominal pulse. Each programmable guide traversal performs 128 useful real MACs. The eight-guide 128 × 128 control uses one real coordinate per native carrier and performs 64 useful real MACs per programmable traversal. Both use optical phase-order sums of Hankel actions and native spatial exchange. Their largest physical switching primitive is 2 × 2.','',
           '## Frozen operating points','',
           'Every completed resident-W row below comes from a distinct pair of dense, row-normalized real matrices, one per stage, and at least 96 independent vectors. One TOPS denotes 10¹² scalar operations per second. One real MAC counts as two operations. In-slot RMS includes all sampled field content during the useful native tooth period.','',
           '| Native matrix | W/device draws | Estimated cell / floor (mm²) | Real TOPS | Protected pump, SOA work + gates (fJ/MAC) | Full ideal carrier variant (fJ/MAC) | First / second in-slot RMS (%) | Lowest first / second local gain (dB) |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    anchors=[]
    for a in data['frozen']:
        full=[x for x in a['held_and_fresh'] if x['complete'] and x['mode'] in ('full discovery residence','independent fixed candidate')]
        if not full:continue
        v=full[0];met=a['peak_to_peak_metrics_on_complete_residences'];r=len(full)
        architecture=f"{a['native_matrix_n']} × {a['native_matrix_n']}"+(' I/Q' if a['unencoded_fixed_tone_auxiliary_guides'] else '')
        lines.append(f"| {architecture} | {r} | {v['routed_optical_estimate_mm2']:.2f} / {v['site_floor_mm2']:.2f} | {v['real_TOPS']:.2f} | {met['core_gate_1V_fj']['max']:.2f} | {met['full_ideal_carrier_plus_pump_gate_fj']['max']:.2f} | {100*met['first_rms']['max']:.2f} / {100*met['cascade_rms']['max']:.2f} | {met['first_min_local_db']['min']:+.3f} / {met['second_min_local_db']['min']:+.3f} |")
        anchors.append(a)
    lines+=['','The protected column charges 25% wall-to-optical high-pump generation, incremental SOA emission and modeled ASE at 12.1%, and every 1 V, 50 Ω gate pulse. The ideal full-carrier column replaces that SOA contribution with complete reservoir replenishment from the fitted saturation energy and lifetime. Actual transparency current, carrier efficiency, drivers, cooling, phase locks and comb-program electronics can increase power. The 10 fJ/MAC target is an energy reference.','',
            'The base IQ256 issues 0.21164 Gvector/s, drives 28 physical gate pulses per completed vector, and uses two 23.18 dB capped-and-trimmed SOAs. With 100 ps current pulses the conditional ideal supply needs approximately 1.65 W peak per SOA and approximately 8.78 fJ/MAC end to end. Real hardware has approximately 43 mW of allowable total average electricity per SOA to reach 10 fJ/MAC under the source and gate assumptions. The native read capture in this anchor is rectangular, the guard splice uses 1.5 ps, and the terminal filter has finite bandwidth. The complete layout, pulse widths, fanout, native drive traffic, and other operating regimes are available in the numerical records. [Frozen reference](curated-shortlist.json) · [Physical clock and layout](frozen-layout-ledgers.json) · [External waveform traffic](external-program-traffic.json).','',
            '## Changing W and preserving the whole optical packet','',
            '| IQ256 case | Input vectors | Independent W per stage | Core and gates (fJ/MAC) | Full ideal carrier (fJ/MAC) | In-slot RMS (%) | Three-period RMS (%) | Min local gain (dB) |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    iq=next(x for x in data['frozen'] if x['id']=='locked-iq256')
    for s in iq['held_and_fresh']:
        lines.append(f"| {s['mode']} · {s['case']} | {s['calls']*s['streams']} | {s['W_per_stage']} | {s['gate_plus_core_fj']:.2f} | {s['ideal_total_carrier_fj']:.2f} | {pair([s['first_rms'],s['second_rms']],1,100)} | {pair(s.get('absolute_full_3T_aperture_rms',[None,None]),1,100)} | {pair(s['stage_min_db'],3)} |")
    power=iq['full_pulse_model'][0]
    lines+=['',f"The IQ256 pulsed-carrier model requires at least {power['required_carrier_injection_efficiency_at_10fJ_instantaneous']:.1%} electrical-to-active-carrier efficiency for instantaneous replenishment, or {power['required_carrier_injection_efficiency_at_10fJ_100ps']:.1%} with 100 ps replenishment pulses. These limits spend the entire remaining electrical budget on terminal carrier replenishment. [Exact fitted reservoir](curated-shortlist.json).",
        '','The fixed reusable source correction is learned from an independent calibration matrix at each stage. It needs the listed numerical calibration probes once per device and no fit probes for each newly supplied W. The ordinary resident operating point can use a per-W simulated fit; its external programming burden is explicitly recorded. The direct fresh run loads 96 independent matrices at each of the two consecutive stages. The 3T metric includes emitted field over one period before and after the native T slot, with zero ideal field in both outside intervals. It is available on the later runs.','',
        '## Source-sensitive and shared-column controls','',
        '| Case | Native width | Independent columns per issue | Estimated mm² | Core and gates (fJ/MAC) | In-slot first / second RMS (%) |',
        '|---|---:|---:|---:|---:|---:|']
    for r in data['explicit_source_guides']+data['shared_W_two_independent_vectors']:
        lines.append(f"| {r['case']} | {r['native_n']} | {r['independent_columns']} | {r['routed_estimate_mm2']:.2f} | {r['with_1V_50ohm_gates_fj']:.2f} | {pair(r['stage_full_rms'],1,100)} |")
    lines+=['','Conventional source-specific banks model a finite intermodal PPLN ridge, the coupled signal and idler aperture, modal access, distributed high-band loss and an independent single-tone front. The shared-idler candidate puts two high pumps and two low signals into a common output mode with actual five-wave depletion. Short source-specific pilots extrapolate cold-fill cost across the stated residence. The favorable flat 0.032-per-pJ computational-bank chart used by the frozen cases remains an unverified material projection. [Material chart](material-dual-bank-loaded.jsonl) · [Five-wave chart](material-duplex-loaded.jsonl) · [Single-guide transfer calibration](source-guide-aperture-replay-check.json).','',
        'A different topology uses one bank to compute two independent columns of the same real W. Its count is two real N × N MVMs per issue. It keeps the complex native field x+i y and restores conjugation with a single-tone DFG before or after the bank. A terminal conjugator can also generate output gain. Its tested high-power, short-pulse and high-return-efficiency operating points are tracked separately. [Basis and source architecture](quadrature.md) · [Two-column loaded data](paired-vector-loaded.jsonl).','',
        '## Native size and optical power constraints','']
    for area in (50.,100.):
        for e1,e2,g in ((.10,.15,-.1),(.12,.18,-.25)):
            rows=[x for x in data['capacity_50_100'] if x['area_mm2']==area and x['area_model']=='footprint_mm2' and x['first_rms_limit']==e1 and x['cascade_rms_limit']==e2 and x['gain_floor_db']==g]
            if rows:
                s=rows[0];desc=f"{s['max_native_n']} × {s['max_native_n']}" if s['max_native_n'] else 'no qualifying frozen case'
                lines.append(f"- {area:.0f} mm², all complete frozen draws below {e1*100:.0f}% / {e2*100:.0f}% and gain ≥ {g:.2f} dB gives {desc}.")
    lines+=['','The 50 and 100 mm² values are reporting objectives. The site floor combines occupied device, waveguide and facet strips. The larger optical-cell model includes feasible flight, return spirals, finite bend radius, controls and access geometry, while the external fiber buffers are excluded. A PDK floorplan, routing and packaged thermal design have not been validated. Row-normalized random-W errors do not bound aligned, nearly dark, or arbitrary operator-norm cases. An aligned rank-one IQ256 can request approximately 507 pJ on this native port and would lose about 5.7 dB to the terminal saturation law under a fixed small-signal program. [Area and throughput frontier](portfolio.json) · [Legal aligned-matrix range](legal-matrix-dynamic-range.json).','',
        f"The branch weak-field screen recorded {w['trials']:,} candidate draws as of {w['update']}. The detailed full-field and timing searches are archived in the per-family numerical ledgers. This export uses the physically evaluated results available by {time} UTC. [Run journal](activity.jsonl) · [Full frozen measurements](qualified-frontier.json)."]
    lines+=['','## Finite shutters, gain saturation and cascades','',
            '| IQ256 hardware or matrix case | Simulated vectors | Read / guard edge (ps) | Core + gates (fJ/MAC) | Estimated area (mm²) | First / second in-slot RMS (%) | Min local dB |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for s in iq['hardware_operating_stress']:
        lines.append(f"| {s['case']} | {s['calls']} | {s['read_shutter_ps']:.1f} / {s['guard_shutter_ps']:.1f} | {s['gate_plus_core_fj']:.2f} | {s['footprint_mm2']:.2f} | {pair(s['full_rms'],1,100)} | {pair(s['min_gain_dB'],3)} |")
    lines+=['','The frozen 128-wide real-only control also passed the actual output fields through four unrelated dense matrices. At 16 vectors per stream and two streams, RMS progressed through 9.8%, 13.8%, 17.5% and 19.9%. Local projected gain can stay near unity while cumulative analog error increases. [Four-stage control](cascade-and-stress.jsonl).']
    for s in iq['cascade_stress']:
        lines.append(f"The {s['depth']}-stage IQ256 control returned {pair(s['full_rms'],1,100)}% RMS on {s['calls']} vectors. [Raw independent matrix run](adaptive-validation.jsonl).")
    fresh=next((x for x in iq['held_and_fresh'] if x['mode']=='fresh independent W'),None)
    held=next((x for x in iq['held_and_fresh'] if x['mode']=='resident W, fixed reusable fit'),None)
    if fresh and held:
        lines+=['',f"Supplying compiled 8+8-bit complex source coefficients once per W moves {fresh['external_compiled_source_bits_per_real_MAC']:.2f} external bits per real MAC for fresh matrices and {held['external_compiled_source_bits_per_real_MAC']:.3f} bits/MAC at 96-vector residence. In the latter case the full-ideal-carrier energy permits at most {held['max_fJ_per_external_source_bit_with_full_ideal_carrier_at_10fJ']:.2f} fJ per supplied bit if the entire service is to reach 10 fJ/MAC. The fresh protected-core allowance is only {fresh['max_fJ_per_external_source_bit_with_protected_core_at_10fJ']:.3f} fJ/bit; its full-ideal-carrier model already exceeds the target before writing. An externally supplied analog optical comb can use a different transport implementation. [External program ledger](external-program-traffic.json)."]
    lines+=['','A four-ordinary-rail 256 × 256 control uses 16 programmable DFG guides and four terminal SOAs. Its complete 96-vector replay gave 12.90% / 18.65% in-slot RMS, +0.188 / +0.116 dB local gain minima, 4.57 fJ/MAC with 1 V gates, and 14.70 fJ/MAC with ideal reservoir replenishment. It supplies 15.28 TOPS over an estimated 101.82 mm². The quadrature-packed two-rail design uses two additional fixed-tone DFG guides, halves the number of SOAs, and roughly doubles matrix operations per unit area. [Completed native-rail controls](adaptive-validation.jsonl).']
    for s in data['post_filter_optical_gate']:
        lines+=['',f"A separate finite terminal gate in {s['case']} yields {pair(s['stage_full_rms'],1,100)}% in-slot and {pair(s['stage_3T_aperture_rms'],1,100)}% three-period RMS, with {s['with_1V_50ohm_gates_fj']:.2f} fJ/MAC in protected work and gates, or {s['full_ideal_pulsed_carrier_fj']:.2f} fJ/MAC in the ideal full-carrier model. Optical-cell area is {s['routed_estimate_mm2']:.2f} mm² on {s['simulated_calls']} simulated vectors. [Finite gate records](terminal-after-filter.jsonl)."]
    lines+=['','The energy comparison versus a measured total amplifier supply is plotted in [terminal rail and occupied area](frozen-energy-area.png).']
    e=data['loaded_evidence']
    lines+=['',f"The branch recorded {e['loaded_multistage_rows']:,} completed multistage observations with sampled-field RMS, representing {e['explicit_program_and_device_config_signatures']:,} distinct recorded architecture, configuration, front and case signatures. Of these observations, {e['at_least_96_explicit_calls']} explicitly replayed at least 96 calls. [Counts and definitions](curated-shortlist.json)."]
    p=HERE/'final.md';tmp=p.with_suffix('.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(p)

if __name__=='__main__':generate()
