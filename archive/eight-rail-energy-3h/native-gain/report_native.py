"""Build the held-out dense accuracy comparison from immutable optical records."""
import json
from pathlib import Path
from statistics import fmean
from qualify_gain import category,eligible,selected
from summarize import read_results

HERE=Path(__file__).resolve().parent


def fields(r):
    return (f"{r['fj_mac']:.2f} | {100*r['rms1']:.2f}% / {100*r['rms2']:.2f}% | "
            f"{r['mingain1']:+.2f} / {r['mingain2']:+.2f} | {'yes' if r['sample_screen'] else 'no'}")


def table(rows):
    lines=['| Circuit and raw record | fJ/MAC | RMS, stage 1 / through stage 2 | Minimum local stage gains, dB | Meets all sample criteria |',
           '|---|---:|---:|---:|---:|']
    for label,r in rows:
        lines.append(f"| [{label}](records/{r['case']}.json) | {fields(r)} |")
    return '\n'.join(lines)


def summary():
    rows=read_results();passed=[r for r in rows if r.get('sample_screen') and eligible(r)]
    candidates=[r for r in rows if eligible(r)];best=selected(rows)
    controls=[r for r in rows if r['case'] in ('low-passive','place-passive','passive-identity')]
    qual=[r for r in rows if r['case'].startswith('qual-') and r['status']=='ok']
    doc=['# Native gain with locked stored weights','',
         f"The separate-selector study evaluated {len(candidates)} active placements or gain settings on the two common dense matrix stages. {len(passed)} met the sampled limits simultaneously. The limits are 16% single-stage RMS, 24% cumulative two-stage RMS, and at least −0.10 dB minimum local gain at each stage. Each screening record has three independent input vectors, two 1024 × 1024 real matrix programs, and three-point Gauss propagation. The shared selectors retain forward-read, backward and write port access in the layout. The numerical tests cover the read direction. [Complete energy, area and error comparison](comparison.csv)",
         '', '## Passive controls and selected active programs','',
         'For each physical route, selection first minimizes the largest threshold violation and then stage-mean energy. A 1 pJ accessible saturation scale and the full set up to the favorable 5 pJ assumption are considered. Coincident selections appear once. The stored-mask calibration uses the original sample. Optical input and row gain, mask adjustment and native SOA gain can differ among the selected settings. [Selection and held-out configurations](qualify_gain.py)', '',
         table([(r['case'],r) for r in controls]+[(k+' · '+r['case'],r) for k,r in best.items()]),'',
         'The six-node, four-vector passive control reproduced all ten compared measurements of the independent production replay exactly. The primary run used the same measured return-loss inputs. The separate-selector PLACE route costs 0.286/0.422 dB per native signal/partial lap outside the guide. The integrated target costs 0.227/0.253 dB. The four-port variant removes the additional partial selector and changes the reference. A positive result on one route needs a matched replay before transfer to another. [Identity verifier](passive_identity.py) · [Independent production record](../run/raw/00138-semantic.json) · [Physical routes](../native-layout.md)', '',
         '## Independent programs and input stresses','',
         'Each held-out dense measurement redraws both matrix programs and the input vectors. The same predetermined physical drive settings and calibration procedure apply to both arrays. Mask trim can be adjusted once from the original screening gain. The held-out tests use the recorded value. The first held-out seed uses six Gauss nodes and four vectors. The second uses three nodes and three vectors. The concentrated-input stress uses two vectors. Device stress raises SOA interface loss, internal spontaneous emission and phase sensitivity. [Locked test definitions](qualify_gain.py)', '']
    if qual:doc.extend([table([(r['case'],r) for r in qual]),''])
    order=HERE/'qualification-plan.json'
    if order.exists():
        plan=json.loads(order.read_text());doc.append(f"The serialized run completed {len(plan['completed'])} planned qualification or optional tap cases. {len(plan['time_limited'])} cases reached the numerical deadline before launch. [Completion record](qualification-plan.json)")
    doc.extend(['','## Precision interpretation','','The samples measure whole-complex-field relative RMS over the physical time window. Stage 2 receives stage 1’s noisy output. Stage-local minimum gain measures coherent projection on the requested field. A positive projection alone can coexist with substantial incoherent error. This qualification establishes a tested set of inputs and matrix draws. Probability of failure over arbitrary operating conditions, device yield, and optical weight-update accuracy require separate evidence. [Optical model](../REPLAY.md)'])
    tapdir=HERE/'tap-controls'
    taps=[]
    for f in sorted(tapdir.glob('*.json')):
        if f.name.endswith('.config.json'):continue
        d=json.loads(f.read_text())
        if d['status']!='ok':continue
        cfg=d['native_gain'];s=d['stages'];diag=[h['raw_meter']['local_gain_diagnostics'][0] for h in s]
        taps.append((f.stem,cfg,s,diag))
    if taps:
        doc.extend(['','## Conditional 10% interferometric signal-arm tap','','Each tap uses two 0.10 dB couplers, 0.025 dB bypass loss, an additional 1 mW/site for phase trim and control, 1 dB total gain-arm access, 0.25 dB distributed internal loss and a linewidth enhancement factor of 2. Each site reserves another 0.25 mm² for couplers, phase control, termination and routing, and 2.35 mm equivalent flight including the active paths. The 32.7 mW bias and 1 pJ saturation are the same as the direct-arm model. The full orthogonal output is terminated, with power saved in the raw meter. The replay assumes matched optical group delay and a frequency-independent 10% tap. Wang et al. measured broadband 10:90 power division. The assumed 0.10 dB excess per coupler, control budget and phase-matched 128-site layout remain fabrication targets. [Tap circuit and noise transfer](tap_soa.py) · [Tap coupler measurements](https://doi.org/10.1364/OL.542474)','',
        '| Layout | fJ/MAC | RMS, one / two stages | Min. stage gains, dB | Packed area | SOA gross gain, dB | Coherent dark-port fraction |','|---|---:|---:|---:|---:|---:|---:|'])
        for name,cfg,s,diag in taps:
            frac=sum(h['sum_terminated_dark_port_pj'] for h in diag)/sum(h['sum_incident_before_tap_pj'] for h in diag)
            doc.append(f"| [{name}](tap-controls/{name}.json) | {fmean(v['fj_mac'] for v in s):.2f} | {100*s[0]['whole_record_rms']:.1f}% / {100*s[1]['whole_record_rms']:.1f}% | {s[0]['min_local_gain_db']:+.2f} / {s[1]['min_local_gain_db']:+.2f} | {cfg['area']['packed']['occupied_mm2']:.1f} mm² | {cfg['active_section_gross_small_signal_db'][0]:.2f} | {100*frac:.2f}% |")
    doc.extend(['','An analytic group-delay check for the optional 10% coherent SOA tap gives a material tolerance for its two arms. At the 1.572 THz comb edge, an untracked relative delay of 5 fs changes accumulated phase over 65 weak-signal returns by 0.45–0.48 rad. A 25 fs error adds about 2.1 dB of edge attenuation and 2.2–2.4 rad of phase. Varying both physical ratios from 10% to 8% or 12% gives approximately 5–6 dB of accumulated transfer change on the two test settings. Fixed errors could be included in mask calibration if enough modulation range and pump power remain. Long-term stability and loaded transfer have to be verified independently. [Group-delay and tap-ratio tolerances](tap-tolerances.json) · [Reproduction](tap_tolerances.py)'])
    return '\n'.join(doc)+'\n'


if __name__=='__main__':
    (HERE/'qualification.md').write_text(summary())
