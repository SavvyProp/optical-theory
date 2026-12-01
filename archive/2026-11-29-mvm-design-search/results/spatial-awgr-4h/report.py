"""Render the four-hour comparison, including energy boundaries, native capacity and physical stress cases."""
import csv
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent

def interval(vals,dec=2):
    if not vals:return '—'
    x,y=vals
    return f'{x:.{dec}f}' if round(x,dec)==round(y,dec) else f'{x:.{dec}f}–{y:.{dec}f}'
def records(name):
    f=HERE/name
    if not f.exists():return []
    with f.open() as fp:return [json.loads(line) for line in fp if line.endswith('\n')]
def main():
    rows=json.loads((HERE/'comparison.json').read_text())['entries']
    campaign=json.loads((HERE/'campaign.json').read_text());sources=json.loads((HERE/'run-index.json').read_text())
    def pick(n,mode='resident96'):
        return next((r for r in rows if r['architecture']==n and r['workload']==mode),None)
    def name_for(q):return f"{q['n']} × {q['n']}"
    def make_table():
        table=['| Native matrix | Spatial rails × physical teeth | Largest sorter | Matrix + output guides | fJ/MAC, 96 vectors per W | fJ/MAC, fresh W | Field RMS, one / two stages | Lowest local gain | Cell area | Sustained TOPS |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for nm in ['Coded stationary 128','Alternate coded stationary 128','Coded stationary 3 rails × 64 coordinates','Coded stationary 4 rails × 48 coordinates',
                   'Coded stationary 4 rails × 64 coordinates','Coded stationary 3 rails × 96 coordinates','Refined three-rail 288','Coded stationary 128, matched TE0/TE1']:
            q=pick(nm);fresh=pick(nm,'fresh')
            if not q:continue
            g=q['maximum_physical_awgr_radix'];sort=f'{g}×{g}' if g else 'Fixed fanout'
            qualifier=' · modal guide' if 'matched' in nm else (' · four dark slots' if nm.startswith('Refined') else (' · alternate pump' if nm.startswith('Alternate') else ''))
            table.append(f"| {name_for(q)}{qualifier} | {q['native_spatial_rails']} × {q['signal_teeth_per_rail']} | {sort} | {q['matrix_nonlinear_guides']} + {q['additional_nonlinear_guides']} | {interval(q['energy_fj_mac_range'])} | {interval(fresh['energy_fj_mac_range']) if fresh else '—'} | {100*q['first_rms_range'][1]:.1f}% / {100*q['two_stage_rms_range'][1]:.1f}% | {q['minimum_sampled_gain_db']:+.2f} dB | {q['occupied_optical_mm2']:.1f} mm² | {q['tops']:.2f} |")
        return '\n'.join(table)
    def lane_table():
        z=[x for x in records('parametric/lane-comparison.jsonl') if x.get('result') and x['id'][1]=='locked' and x['id'][2]==x['id'][3]]
        table=['| Local lanes per input/output pair | Physical wavelength sorter | Matrix guides | Laps | Cell area | TOPS | fJ/MAC | One / two stage RMS |','|---:|---:|---:|---:|---:|---:|---:|---:|']
        for x in sorted(z,key=lambda x:x['id'][2]):
            r=x['result'];L,g=x['id'][2:4];a,b=r['layers'];table.append(f"| {L} | {str(g)+'×'+str(g) if g>1 else 'Fixed'} | {r['physical_DFG_sites']} | {r['physical_base_geometry']['visits_per_guide']} | {r['occupied_optical_mm2']:.1f} mm² | {r['actual_TOPS']:.2f} | {max(s['with_1V_gates_fj'] for s in (a,b)):.2f} | {100*a['whole_record_rms']:.1f}% / {100*b['whole_record_rms']:.1f}% |")
        return '\n'.join(table)
    def budgets():
        reg=list(csv.DictReader((HERE/'mixed-area.csv').open()));text=[]
        for b in (50,100):
            for sc in [1.,1.10]:
                r=next((x for x in reg if x['ledger'].startswith('Weight and output pump electricity plus 1 V') and x['workload']=='resident96' and int(float(x['budget_mm2']))==b and float(x['area_multiplier'])==sc and float(x['max_rms1'])==.1),None)
                if r:text.append(f"| {b} mm² | {sc:.2f}× | {r['max_individual_matrix_n_of_any_eligible_design']} | {float(r['aggregate_tops']):.2f} | {r['independent_cells']} |")
                else:text.append(f"| {b} mm² | {sc:.2f}× | — | — | No tested configuration met this combination |")
        return '\n'.join(['| Area budget | Applied area multiplier | Largest single N | Best installed TOPS | Complete cells providing that throughput |','|---:|---:|---:|---:|---|',*text])
    def alt_table():
        wanted=[('Archived four-guide DFG 64','Four-guide control'),('A64-matched 64 one-shot local / repeated W','Native eight-rail 8×8 tile'),('Widely linear I/Q 256','Two-quadrature 256'),
            ('Coded traveling 128','Traveling 128 with optical restoration'),('Traveling 128 with complete carrier supply','Traveling 128 with carrier-current model')]
        table=['| Architecture | N | Area | TOPS | Resident fJ/MAC | Fresh fJ/MAC | RMS, one / two | Ledger |','|---|---:|---:|---:|---:|---:|---:|---|']
        for n,name in wanted:
            q=pick(n);f=pick(n,'fresh') or pick(n,'fresh-cost-only')
            if not q:continue
            d=('Weight + incremental SOA' if q['ledger'].endswith('SOA energy') else ('Weight + incremental SOA + gates' if 'incremental' in q['ledger'] else ('Weight + current + gates' if 'current' in q['ledger'] else 'Both pumps + gates')))
            table.append(f"| {name} | {q['n']} | {q['occupied_optical_mm2']:.1f} mm² | {q['tops']:.2f} | {interval(q['energy_fj_mac_range'])} | {interval(f['energy_fj_mac_range']) if f else '—'} | {100*q['first_rms_range'][1]:.1f}% / {100*q['two_stage_rms_range'][1]:.1f}% | {d} |")
        return '\n'.join(table)
    def checks():
        ss=json.loads((HERE/'stress-summary.json').read_text())
        found=[]
        raw=ss.get('specified material and priced RF drive',[])
        for n in (128,192):
            z=[x for x in raw if x['native_width']==n]
            if not z:continue
            best=min(z,key=lambda x:max(x['energy_fj_per_mac'])+160*max(0,x['full_one_two_rms'][0]-.10)+110*max(0,x['full_one_two_rms'][1]-.15))
            es=best['energy_fj_per_mac'];a,b=best['full_one_two_rms']
            found.append(f"| {n} × {n} | {best['source_key'][2]} | {best['observed_vectors']} | {best['cell_mm2']:.1f} mm² | {max(es):.1f} | {100*a:.1f}% / {100*b:.1f}% |")
        if not found:return ''
        return '\n'.join(['The following joint screens propagate a specified TE₀/TE₁ matrix guide, solve a passive return for the longer gate, integrate a voltage-priced RF waveform, and retain the optical output pump. The electrode column gives length in mm, the number of sections on its RF line, the lap in ps, and the number of interleaved streams. Each displayed point balances modeled energy and error within that width. These are short screens on component models. [Joint stress results and source keys](stress-summary.json)','',
             '| Matrix | Electrode and clock | Vectors | Area | fJ/MAC | One / two stage RMS |','|---|---|---:|---:|---:|---:|',*found])
    def probe_control():
        ss=json.loads((HERE/'stress-summary.json').read_text())
        qs=sorted(ss.get('fresh words without per-matrix gain fitting',[]),key=lambda x:x['native_width'])
        if not qs:return ''
        table=['Each test uses a new matrix on every input and disables the per-matrix rail-gain fit on the frozen device. The optical pump return still uses the compiler’s predicted mean field. The comparison isolates the gain-fit assumption on prepared optical weights. [Fresh matrices without gain probes](stress-summary.json)','',
               '| Width | Fresh matrices per stage | Fresh fJ/MAC | Whole-record RMS, one / two | Minimum sampled local gain |','|---:|---:|---:|---:|---:|']
        for q in qs:
            a,b=q['full_one_two_rms'];g=min(q['minimum_local_gain_one_two_db'])
            table.append(f"| {q['native_width']} | {q['observed_vectors']} | {max(q['energy_fj_per_mac']):.2f} | {100*a:.1f}% / {100*b:.1f}% | {g:+.2f} dB |")
        return '\n'.join(table)
    root=pick('Coded stationary 128');scaled=pick('Coded stationary 3 rails × 64 coordinates')
    larger=pick('Refined three-rail 288');alt=pick('Alternate coded stationary 128')
    def scaled_result():
        if not larger:return ''
        return (f"The four-dark-slot 288×288 cell uses {larger['pump_teeth_per_spectrum']} pump addresses per guide over "
                f"{larger['pump_program_span_thz']:.2f} THz. It earns {larger['useful_mac_per_physical_matrix_guide_traversal']:.1f} real MACs per "
                f"matrix-guide traversal and delivers {larger['tops_per_occupied_mm2']:.3f} TOPS/mm². At the upper observed energy it uses "
                f"{larger['worst_electrical_pj_per_vector']:.0f} pJ/vector and {larger['worst_electrical_pj_per_native_output']:.2f} pJ/output. "
                f"The three-rail 192 uses {scaled['worst_electrical_pj_per_native_output']:.2f} pJ/output. Increasing the comb width in this case saves energy per output as well as per MAC. "
                f"The highest one-stage error across the 288-wide resident tests is {100*larger['first_rms_range'][1]:.1f}%. "
                "[Independent 288-wide optical waveform test](parametric/size-refine-96-heldout.jsonl)")
    def samples():
        names=['Alternate coded stationary 128','Coded stationary 3 rails × 64 coordinates',
               'Coded stationary 4 rails × 64 coordinates','Refined three-rail 288']
        segments=[]
        for name in names:
            r=pick(name);f=pick(name,'fresh')
            if r and f:
                count=sum(f['calls_per_cohort'])
                segments.append(f"{r['n']}×{r['n']} used {r['cohort_count']} × 96 resident vectors and {count} changing matrices per stage")
        return '. '.join(segments)+'.'
    def long_result():
        qs=records('parametric/longspan-sequence-stationary-edge.jsonl')
        complete=[r['result'] for r in qs if r.get('result',{}).get('calls',0)>=2048]
        if not complete:return ''
        r=complete[0];v=r['layers']
        return (f"The frozen 128-wide circuit also completed {r['calls']:,} vectors and {r['distinct_matrices_per_stage']} matrices per stage. "
                f"The two stages used {min(x['finite_run_with_1V_gates_fj'] for x in v):.2f}–{max(x['finite_run_with_1V_gates_fj'] for x in v):.2f} fJ/MAC over the actual sequence including the initial output-pump fill. "
                "[Long physical pump sequence](parametric/longspan-sequence-stationary-edge.jsonl)")
    def power(q):
        p=q['mean_pj_vector_by_supply'];w,a,g=(sum(p[k])/2 for k in ('weight_pump_pj','restoration_pj','gate_pj'))
        return f"{w:.1f} pJ for weights, {a:.1f} pJ for optical output restoration and {g:.1f} pJ for the switch terminations"
    status=('ran' if campaign['status']=='complete' else 'is scheduled to run')
    text=f"""# Four-hour spatial-WDM MVM comparison

The agent-guided numerical search {status} from **14:09 to 18:09 Singapore time, November 28, 2026**. It compares arbitrary dense signed-real matrices on spatial ports carrying frequency combs. Every physical AWGR used in the principal designs has eight ports per side or fewer. All quoted throughput counts two operations per useful real MAC.

## Powered optical outputs

The most promising family keeps each input/output block in its own set of DFG waveguides, sums the outgoing fields once and uses a pumped nonlinear guide to restore each output rail. The 128-wide version fits one complete cell in the 50 mm² site budget. A third spatial rail supports a 192-wide cell near 95 mm². Its two-port cyclic sorters, 18 matrix guides and three optical output guides sustain {scaled['tops']:.2f} TOPS. Both designs return the entire field on the same native comb encoding they accept.

{make_table()}

Energy includes electrical launch and replenishment of the supplied weight combs, cold weight fill over the stated use count, an independently recycled output pump with its electrical source loss, and switching into 50 Ω at the assumed 1 V. The high-frequency output pump can remain resident when W changes. The fresh column loads an independently generated matrix for every vector. Energy ranges cover both stages and the available independent test runs. The RMS and gain columns describe the 96-vector workload, using the worst reported cohort RMS and the lowest sampled clean field gain. Each stage has its own independent W. A dash denotes an unavailable independent test. All rows use projected matrix conversion except the row marked “modal guide,” which propagates a specified TE₀/TE₁ cross section and its matched passive return.

{samples()} These sample sizes refer to the alternate 128 pump, three-rail 192, four-rail 256 and four-dark-slot 288 rows respectively. [Per-cohort counts and sources](comparison.json)

The projected 256-wide cell exceeds the 100 mm² reference budget. The three-rail 288-wide cell increases capacity by carrying 96 coordinates per rail on 100 physical teeth. Its 50 visits per matrix guide use fewer physical guides than the four-rail 256. Its original time encoding exhibits larger field error. A second candidate reserves four dark time slots in the fixed native encoding to protect the switching interval. The machine-readable results give per-seed and per-workload evidence. [Same-width energy, density and part-count frontiers](pareto.csv)

{scaled_result()}

At the upper ends of the resident ranges, the 128-wide design costs **{root['worst_electrical_pj_per_vector']:.1f} pJ/vector**, or **{root['worst_electrical_pj_per_native_output']:.2f} pJ/output**. The three-rail 192-wide design costs **{scaled['worst_electrical_pj_per_vector']:.1f} pJ/vector**, or **{scaled['worst_electrical_pj_per_native_output']:.2f} pJ/output**. Its fJ/MAC falls as each output accumulates 192 terms. Its occupied-area density increases from {root['tops_per_occupied_mm2']:.3f} to {scaled['tops_per_occupied_mm2']:.3f} real TOPS/mm².

The 128-wide cell consumes {power(root)} per vector. The 192-wide, three-rail cell consumes {power(scaled)}. At a 10 fJ/MAC envelope the latter leaves about **{scaled['all_unpriced_mW_at_10_fJ']:.0f} mW** for everything outside this electrical ledger. Thermal control, laser idle power, clock synthesis, and the electronics that originally write the supplied optical masks would draw from that allowance. [Exact frozen settings and both workloads](comparison.json) · [Pump and gate ledgers](parametric/README.md)

At 128×128, changing the operating point of the same two-rail architecture yielded {interval(alt['energy_fj_mac_range'])} resident fJ/MAC over {alt['cohort_count']} independent cohorts. At 192×192, four rails also give a useful fresh-matrix trade. They bring fresh energy below 10 fJ/MAC by reducing the pump reload cost. Their sustained throughput is 8.69 TOPS. Three rails yield 24.91 TOPS on comparable area. [Frozen settings, cohort sizes and error windows](comparison.json)

![Electrical energy contributions on the two workloads and sustained useful throughput versus occupied area](comparison.svg)

## What the guides compute

The three-rail 288×288 optical layout shows all nine block connections and expands one even/odd DFG guide pair. [Optical layout and Hankel sums](../../design/spatial-dfg288/optical-layout.svg)

With H spatial rails, F physical teeth per rail and d real coordinates per rail, the matrix has width Hd. Each of the H² input/output pairs has L nonlinear guides. A physical guide repeatedly applies a programmed Hankel map to a differently delayed copy of its input. The F distinct Fourier phases resolve entries that share a pump sum frequency. Their coherently accumulated outputs specify any dense F×F block. A rectangular isometry U embeds the desired matrix into this physical transform. Programming U W Uᵀ makes the two-beam conjugating DFG emit U W x for any real x. The fixed code concentrates optical energy away from the time when the switches change state. The next stage directly accepts that same U W x waveform. [Physical all-column checks, exterior frequencies and two-layer code checks](parametric/coded-port-basis.json)

For 192×192, each of three rails carries 64 independent real coordinates on 72 teeth at 25 GHz. Every input rail contributes to every output rail. Two matrix guides per pair each make 36 visits. Across 648 matrix-guide traversals this produces 36,864 useful MACs, or **56.9 MACs per traversal**. The 147 pump addresses on each guide cover 3.65 THz. The 18 simultaneous programmed spectra occupy 2,646 spatial-frequency slots. Across the 36 visits the supplied program occupies 95,256 complex tooth slots per matrix. The output pump guides earn zero extra MACs. The 128-wide circuit uses two rails, 68 physical teeth per rail, 34 visits and 60.2 useful MACs per traversal. At the same native 192 width, the four-rail, 48-coordinate alternative uses one guide per input/output pair and needs 52 visits. Its longer circulating word fits one stream in the lap. The three-rail design fits two streams and issues a finished vector every 2.96 ns. [192-wide holdouts](parametric/spatial-3x64-heldout.jsonl) · [128-wide holdouts](parametric/pilot-dense-stationary-edge.jsonl)

## How much spatial routing pays

This controlled 128-wide screen keeps both rails, 72 physical teeth per rail, source coefficient, gain and dense matrix draw fixed. More local lanes shorten the optical program and add guides, clock loads and optical routing. The schedule also has to clear and restart the circulating fields. The table shows the first 16-vector screen at each matched radix. The journal includes fixed fanout and port-loss controls at the same lane count.

{lane_table()}

A single shallow Monarch product has rank-one subblocks after its shuffle. Eight rank terms suffice for the arbitrary 64-wide square case. In a coordinate version a small router gathers the input groups, and successive local DFG tiles cover all coefficients. In the strict 8×8 design, eight rails of eight teeth go through one 8×8 AWGR. Each of eight matrix guides computes one independently weighted 8×8 tile per visit and makes eight visits. This achieves 64 useful MACs per matrix-guide traversal. It uses 132 pump teeth per site-slot and 237 addresses across the chip, spanning 5.90 THz. A ten-port logical router was also evaluated as five 2×2 and two 5×5 physical devices. [Rank, shuffles and local layouts](monarch/README.md) · [Program counts and independent holds](monarch/shortlist.json)

## Other architectures

{alt_table()}

The I/Q design places two independent real coordinates on each tooth and realizes an arbitrary real map by combining two independently programmed complex branches. Its locked 256-wide setting uses 16 matrix guides, two fixed-tone DFG guides and two semiconductor optical amplifiers. The incremental energy entry prices extracted signal and spontaneous emission. Some I/Q residence records measure RMS over the native word. The true-fresh 96-matrix test measured 10.4% / 14.5% in the word and 13.8% / 17.1% over the wider 3T record. The idealized full carrier supply on the same hardware costs about 8.6 fJ/MAC including 1 V gates. Finite current pulses, amplifier phase chirp, terminal switching and static power materially affect this comparison. A commodity fixed semiconductor bias is too large for many of these cells. A measured QD-SOA noise figure establishes no independent evidence for achieving the modeled gain on the remaining milliwatt budget. The four-guide fresh control reprices its held program at one use. The local 8×8 fresh entry here comes from its separate changing-matrix stream. Its 96-input cold-launch control holds W fixed. The new optically restored fresh entries change the physical program on each input. [Actual fresh local matrices](monarch/genuine-fresh-stream.jsonl) [I/Q operating points and carrier budget](modes/curated-shortlist.json) · [Complete current model](carrier-gain/README.md)

Two counterpropagating blocks can share one PPLN waveguide. The nominal 128-wide physical case uses four matrix guides and can compute 64 real MACs per direction, or 128 per simultaneous use of one guide. An independent two-ended physical-bus replay gave 8.46–8.57 incremental fJ/MAC and 9.0% / 12.9% RMS. The analogous projected six-guide 192-wide design reaches 22.34 TOPS on 42.46 mm² at 2.52–2.58 incremental fJ/MAC, 9.3% / 13.5% RMS on 96 inputs. Its ideal scalar matrix slope and incremental semiconductor amplifier ledger make it a separate component-efficiency candidate. Electrode timing, backscatter, phase matching of unwanted terms and differential group delay limit the speed and yield. A serial product of repeated Hankel factors also remains in the comparison. The archived 128-wide product uses 66 visits and 255 programmable teeth, at about 129 partial fJ/MAC on its balanced-FWM budget. Dense inversion in that baseline was independently tested at N=8. [Reciprocal and one-way modal comparison](fabric/family-comparison.json) · [Repeated-Hankel control](control/repeated-hankel.json)

## Matrix capacity and area

The table below uses the same powered-pump and 1 V switch ledger for the 96-vector workload, and requires the observed worst cohort to stay within 10% / 15% one- and two-stage RMS and −0.1 dB sampled local gain. These are reporting bands. The comparison files also retain less accurate designs, slightly lower gains and cells above 100 mm². A 1.10× area allowance tests how much the answer depends on optimistic site packing.

{budgets()}

Throughput is the sum across independently operating complete cells. The largest native matrix counts the independent coefficients of one programmable device. Unoccupied area can be filled with a different proven cell where one fits. Photonic area includes on-chip routing, optical registers, guides, filters, gates and pump landings. External fiber storage occupies package space. For separate physical controls, closing all eight one-way 128-wide rings in their own racetracks required about 111 mm² versus a 36.6 mm² occupied-site estimate. Four reciprocal rings required about 64 mm² versus 28.5 mm². The 192-wide coupon using a 1.25 mm gate cost 48.4 mm² by occupied sites and 162.8 mm² by independent closed-ring rectangles. Other multipliers can fill some of the enclosures if an array floorplan permits. [Closed return geometries](fabric/closed-return-layouts-v2.jsonl) 

The near-cutoff TE₁ passive return also needs special bend routing. Its weakly confined narrow segment must remain straight in the current design, with larger-radius turns in the wider section. A separately costed, bend-free 128-wide alternative uses four straight guides with coated end facets and tapered mode selectors. Its 41.0–49.7 mm² estimate includes its end structures. With the additional optical access loss it reached 12.41 TOPS, 12.19–12.40 incremental fJ/MAC and 13.2% / 19.5% RMS at 96 reads. The results use estimated geometry ahead of foundry placement and full-chip electrical extraction. [Straight four-guide return](fabric/facet-taper-priced-96.jsonl) · [Per-objective frontiers](fixed-area.csv) · [Mixed-cell packing and routing-area sensitivities](mixed-area.csv) · [Separate geometry-only limits](fabric/duplex-capacity-census.json)

## Physical checks that change the decision

{checks()}

Separate 12-vector material screens retain the compact 1 V switch assumption. A three-rail 192-wide TE₀/TE₁ case used 15.2–15.5 fJ/MAC at 11.1% / 16.2% error. The three-rail 288-wide circuit on its initial encoding used 24.0–24.1 at 18.0% / 24.5% under the corresponding optical model. The wider comb places many more pump–signal pairs away from the best phase-matched frequency. These cases give concrete material targets for the scalar-coefficient projections. [Frequency-dependent material replays](stress-summary.json)

Near-unity local gain is compatible with increasing field error over a chain. A four-stage, 128-wide modal control accumulated about 9.8%, 13.8%, 17.5% and 19.9% RMS through four independent matrices. Eight-stage controls in the local-tile study reached roughly 34–45%. These runs measure separate hardware families and illustrate the additional precision constraint on deep optical chains. [Four-stage port replays](modes/cascade-and-stress.jsonl) · [Eight-stage local tile](monarch/eight-stage-iq.jsonl)

- **Switch voltage and accumulated loss.** The nominal compact switch assumes 1.9 mm length, a 1 V swing and ps-scale transitions together. A fabricated 5 mm TFLN phase modulator with a 2.2 V·cm voltage–length product requires about 4.4 V. A longer electrode reduces voltage and consumes lap flight, incurs optical loss and changes packet timing. The RF sweep solves propagation and common-waveform predistortion for one to eight loads, prices the RF source at 65% wall efficiency and charges both optical deskew paths. An operating point reporting 6 fJ with the nominal gate cannot inherit that value with a different gate. [Matched RF and optical replays](parametric/rf-search-heldout.jsonl) · [Electrode area and voltage trade](fabric/electrode-length-trade.json) · [Fabricated TFLN modulator](https://doi.org/10.1002/adpr.202200216)
- **Mode overlap, return loss and pump lifetime.** The 128-wide TE₀/TE₁ row includes a specified active length, wavelength-dependent phase matching, passive return segments, and accumulated dispersion. The independent output guide still uses a projected SHG coefficient. The material and waveguide process, gate and packaged return have yet to be combined in a device. The same projected 128 circuit rises to about 11.6 fJ/MAC at the archived matrix coefficient and 14.1 at 4.5 dB return loss. A 384-vector run of the projected compact cell used 6.21–6.24 fJ/MAC. A 576-vector sequence that changed W every 96 vectors used 6.38–6.39 fJ/MAC. Depletion and round-trip loss still consume energy on each read. [Actual pump-residence sequences](stress-summary.json) [Coefficient and return sweeps](parametric/technical-operating-stationary-edge.jsonl) · [Physical guide replay](parametric/material-matched-heldout.jsonl) · [Computed fiber return on the actual mask](fabric/physical-fiber-ledger.json)
- **Optical accuracy has an operating range.** Full-record error includes the intended 40 ps word and both adjacent 40 ps windows in the powered family. A legal orthogonal matrix and signed input that concentrate the optical field caused about 32% / 49% error in the direct 68-tooth implementation. A second, norm-preserving stress that concentrates the vector on one optical rail exceeded 50% RMS at nominal brightness. A pulse-localized coordinate basis improves this test. It cannot establish a uniform accuracy bound for every W and input amplitude. Full bases, finite pump coefficient resolution, named matrix families and shared-clock tests are available. [Signed challenge and complete basis](parametric/direct-stress-stationary-edge.jsonl) · [Native pulse comparison](parametric/nyquist.jsonl) · [Shared-clock optical replays](parametric/full-residence-clock128.jsonl) · [Finite weight precision](parametric/compact-source-precision.jsonl)
- **Source and calibration boundary.** The primary designs accept prepared complex weight spectra and a native-coded input comb. Eight simulated calibration vectors per matrix set rail gains on the main 128 and 192 settings. A physical calibration that consumed those vectors would cost both clock slots and energy. The remaining overhead before 10 fJ/MAC can be divided among the programmed addresses. At 96 uses the three-rail case has roughly 150 fJ per written complex pump-tooth slot left for all source programming if every other unpriced rail consumed zero. Some competitors also require larger calibrations. The fourier and nonlinear propagation code is available for a supplied dense matrix. [Compiler and physical field propagation](parametric/stationary_edge.py) · [Monarch probe occupancy](monarch/calibration-occupancy.json)

If the eight gain probes per independent W must be sent through the device, 96 useful vectors use 104 issue slots and a single useful vector uses nine, before any additional write time. The offline compiler in the main table does that work on a model. Its computing energy and the cost of writing already-supplied spectra are outside the estimate.

{probe_control()}

{long_result()}

Each principal router stayed within the requested 8×8 preference. A characterized 8×8 device and a separate published 32×32 demonstration illustrate the range of the literature. The search charges the modeled pitch-specific loss, crosstalk and area. An eight-port coarse-grid device supplies only partial evidence for the proposed fine-pitch component. [Characterized 8×8](https://iris.polito.it/handle/11583/2972259) · [32×32 demonstration](https://pubmed.ncbi.nlm.nih.gov/37157298/)

The research tracks iterated on guide routing, spatial and spectral encoding, rank completion, pump reuse and the mechanism that restores the optical output. The selected primary journals contain {sources['selected_workload_journal_records']:,} numerical records, including repeated tests and rejected settings. Geometric enumeration and most independent holdouts are additional. [Iteration record](campaign.md) · [Scope and metric definitions](comparison-method.md) · [Timestamped run index](run-index.json) · [Cross-checks on throughput, radix, electrical energy and basis errors](validation/comparison-audit.json)
"""
    (HERE/'README.md').write_text(text)
if __name__=='__main__':main()
