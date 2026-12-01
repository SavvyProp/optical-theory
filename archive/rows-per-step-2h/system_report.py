"""Regenerate a concise full-replay verification note from complete receipts."""
from pathlib import Path
import json
from statistics import mean

HERE=Path(__file__).resolve().parent
N=1024
def run():
    results=HERE/'replay/results'
    by_id={}
    extra_holdouts=[]
    for f in results.glob('*.json'):
        if not f.name.endswith('.progress.json'):
            obj=json.loads(f.read_text())
            ordinal=f.name.split('-',1)[0]
            if obj.get('status')=='ok':
                if ordinal.isdigit():by_id[int(ordinal)]=(f,obj)
                else:extra_holdouts.append((f,obj))
    out=['# Loaded optical verification','','Each completed receipt contains fields for two independently drawn real matrices in cascade, with a separate native optical waveform for every input vector. The DFG integrator propagates the signal, partial sum, and depleted weight pump through all eight column guides. The native input and output share eight optical rails, each carrying the same 132-tooth code for 128 signed real coordinates.','',
         '## Independent dense and margin checks','','The table uses complete runs that include pulse guards, quantum noise in the amplifier models, realistic temporal routing, static dispersion compensation and input-column deskew. RMS is relative complex field error across the entire three-word record, including both guards. Gain is the lowest measured coherent projection across the tested inputs and both layers. The nominal delivered-pump energy amortizes one matrix fill across 96 independent reads.','',
         '| Record | Rows per step | Matrix guides | Vectors per matrix | fJ/MAC | RMS after one | RMS after two | Weakest gain, dB |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for i in [117,119,121,123,118,120,122,124,125,126,151,152,153,156,157,158,159,160,161,162,163,166,167,168,169,171,172,174]:
        if i not in by_id:continue
        f,r=by_id[i]; s=r['spec']
        out.append(f"| [{f.stem}](results/{f.name}) | {s['m']} | {r['matrix_guides']} | {s['calls']} | {r['mean_total_fj']:.3f} | {100*r['one_stage_rms']:.2f}% | {100*r['two_stage_rms']:.2f}% | {r['worst_local_gain_db']:+.3f} |")
    for f,r in extra_holdouts:
        s=r['spec']
        out.append(f"| [{f.stem}](results/{f.name}) | {s['m']} | {r['matrix_guides']} | {s['calls']} | {r['mean_total_fj']:.3f} | {100*r['one_stage_rms']:.2f}% | {100*r['two_stage_rms']:.2f}% | {r['worst_local_gain_db']:+.3f} |")
    out+=['','## Destination-switch holdouts','','These independent runs retain the loaded DFG waveforms and charge the modeled drive and propagation loss of the seven destination-demultiplexer switches. The six- and nine-millimeter electrodes suppress the native-clock RF cost. Each linked record identifies the calibration, matrix and input seed used for its complete optical replay.','',
          '| Record | Rows per step | Total nonlinear guides | fJ/MAC | RMS after one | RMS after two | Weakest gain, dB |','|---|---:|---:|---:|---:|---:|---:|']
    for f in sorted((HERE/'output_demux/results').glob('*.json')):
        if f.name.endswith('.progress.json'):continue
        r=json.loads(f.read_text())
        if r.get('status')!='ok':continue
        out.append(f"| [{f.stem}](../output_demux/results/{f.name}) | {r['spec']['m']} | {r['nonlinear_guides']} | {r['mean_total_fj']:.3f} | {100*r['one_stage_rms']:.2f}% | {100*r['two_stage_rms']:.2f}% | {r['worst_local_gain_db']:+.3f} |")
    out+=['','Each output coordinate contains eight independently weighted 128-element dot products. Every vector therefore performs 1,048,576 useful signed-real MACs at each layer. A 6.7 ns vector issue period corresponds to 149.25 million vectors/s and 313.01 TOPS when a MAC counts as two operations. The shorter input slot train listed in each receipt gives a scheduling bound; the matched figure also allows the shared pump and amplifier program to reset.']
    out+=['','## Weight reuse','','The 96-read pump audits repeat an identical post-amplifier optical probe at reads 1, 32, 64, and 96 with independent words between the repeats. Each of three spatial or temporal locations has four fixed native carrier buses.']
    for name in ('65-64-gain-allocation','66-32-gain-allocation'):
        f=HERE/'replay/reuse'/f'{name}.json'
        if f.is_file():
            z=json.loads(f.read_text());drift=max(max(q['max_relative_circulating_weight_drift_by_read']) for q in z['records'])
            out+=['',f"The {name.split('-')[1]}-row case changed its same-input field by at most {100*z['max_relative_repeat_field_change']:.3f}% across probe reads. Its largest relative circulating pump change was {100*drift:.3f}%. [Selected-guide probe](reuse/{f.name})"]
    out+=['','## Signed-real compilation and dynamic range','','The conjugate-pair code has real rank 128 per rail for every tested choice of one member of each pair. All 1,024 basis vectors of two independent dense matrices reproduce the requested signed-real outputs in the ideal calculation. The power-gain-limited 40 dB analytic PSA leaves a 0.01% field term from the attenuated quadrature. Actual finite-waveform error is measured separately above. [Basis, complete matrices and three-word fields](mirror-basis.json)','','Concentration tests send a dense equal-magnitude signed input through a norm-preserving Householder matrix. Its first output has the same total energy concentrated into the indicated number of coordinates. The second matrix maps that bright state back to the original distributed signed vector. This measures amplifier dynamic range in both directions.','','| Record | Bright output coordinates | Rows per step | fJ/MAC | One-stage field RMS | Two-stage field RMS | Weakest gain, dB |','|---|---:|---:|---:|---:|---:|---:|']
    for i in [31,32,51,52,60,62,129,130,131,132,133,134]:
        if i not in by_id:continue
        f,r=by_id[i];s=r['spec'];count=s['challenge'].split('-')[1] if s['challenge'].startswith('spread-') else 1
        out.append(f"| [{f.stem}](results/{f.name}) | {count} | {s['m']} | {r['mean_total_fj']:.2f} | {100*r['one_stage_rms']:.2f}% | {100*r['two_stage_rms']:.2f}% | {r['worst_local_gain_db']:+.2f} |")
    if (HERE/'replay/crest-probe.json').exists():
        out+=['','A separate scan with independently noisy, depleted input and output PSAs resolves the saturation threshold with an ideal intervening matrix. For the 545377 seed, concentrating the total output energy on 8, 32, 128 or 256 coordinates gave 61.3%, 32.8%, 14.0% and 13.1% first-layer field error. [Restoration-only concentration scan](crest-probe.json)']
    out+=['','## Repeating the input within a single weight packet','','A 2×2 interferometer with a 41.67 ps differential delay makes two copies of the native word. Both output ports feed existing disjoint row groups. On the complementary port, the second copy of the weight pulse has the same phase reversal as the data. A three-copy variant uses balanced three-port optical interferometers and delays of zero, one and two words. The pump phase follows the phase of each data copy. The DFG therefore adds the same products in all three periods. These runs propagate the entire longer pump and charge the front amplifier and spatial distribution losses. The one-period receiving filter takes the place of the longer original collecting aperture.','',
         '| Record | Rows per step | Input-word copies | Matrix guides | fJ/MAC | One-stage field RMS | Two-stage field RMS |','|---|---:|---:|---:|---:|---:|---:|']
    for i in [111,112,113,114,141,142,143,144,154,155]:
        if i not in by_id:continue
        f,r=by_id[i]
        copies=(r['stages'][0].get('duplicated_word') or {}).get('count',2)
        out.append(f"| [{f.stem}](results/{f.name}) | {r['spec']['m']} | {copies} | {r['matrix_guides']} | {r['mean_total_fj']:.2f} | {100*r['one_stage_rms']:.2f}% | {100*r['two_stage_rms']:.2f}% |")
    out+=['','## Model checks','','The legacy finite solver and its explicit precompiled-mask path give the same physical field and weight pump energy on identical settings. Multiple receiving carriers are drawn from the same nonlinear trace. A separate fixed-QPM control confirms that shifting the grating center changes the physical response. [Solver controls](solver-controls.json)','','Spontaneous photon checks use the adjoint of each fixed calibrated pump and include distributed loss. The samples cover the accepted native mode and its two immediate neighbours on three destination rails before the final passive reassembler. Finalists retain the reported scalar vacuum sensitivity for the loaded two-layer replay. [Sampled pump and noise receipts](noise/)','','The time-dependent row-cavity screen replaces a rectangular averaging collector with coupled temporal capture and release. Coupler electrodes must fit within a round trip. Each shared 50 ohm electrode is charged for its simulated voltage waveform. The two-bin lossless control reduces exactly to the target dot product and its finite-electrode candidates show the RF cost of approaching that behavior. [Cavity screen](cavity-screen.json)','','The energy boundary includes the delivered weight pumps, both amplifier pumps and RF switching. It assumes unit source efficiency. The fixed optical feed replenishes an external weight reservoir between reads. The 96-read audit assumes phase-stabilized returns. Source programming, active phase stabilization, package dissipation and sustained noise over a long chain of different matrices require separate characterization. All metrics are simulation results.']
    out+=['','## Reproducing an individual result','','From the repository root, run the following with NumPy and SciPy available. The configuration contains the random seed, material and return assumptions, clock, optical routing, and numerical resolution. The output includes both stage ledgers and source fingerprints.','',
          '```sh','OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python archive/rows-per-step-2h/system_replay.py \\',
          '  archive/rows-per-step-2h/replay/settings/117-64-holdout.json \\',
          '  /tmp/optical-rows-64-replay.json --workers 2','```']
    (HERE/'replay/README.md').write_text('\n'.join(out)+'\n')
    discrepancies=[]
    ledgers=[]
    all_receipts=list(by_id.values())+extra_holdouts
    for f,r in all_receipts:
        expected=r['matrix_guides']*(N//r['spec']['m'])
        stages=r['stages']
        if any(s['visits_per_vector']!=expected for s in stages):discrepancies.append(f.name)
        keys=('matrix_fj','input_amp_fj','output_amp_fj','native_gate_rf_fj','input_replay_rf_fj',
              'input_replay_pump_fj','output_reassembly_rf_fj')
        ledgers.extend(abs(s['total_fj']-sum(s.get(k,0.) for k in keys)) for s in stages)
        ledgers.append(abs(r['mean_total_fj']-mean(s['total_fj'] for s in stages)))
    audit=dict(numerically_completed_named_cases=len(all_receipts),physical_visit_discrepancies=discrepancies,
               largest_absolute_energy_ledger_discrepancy_fj_mac=max(ledgers))
    (HERE/'replay/ledger-checks.json').write_text(json.dumps(audit,indent=1)+'\n')
    if discrepancies or max(ledgers)>1e-9:raise ValueError("Loaded energy or physical-visit counts disagree.")
if __name__=='__main__':run()
