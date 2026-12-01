# Four-hour spatial-WDM MVM comparison

The agent-guided numerical search ran from **14:09 to 18:09 Singapore time, November 28, 2026**. It compares arbitrary dense signed-real matrices on spatial ports carrying frequency combs. Every physical AWGR used in the principal designs has eight ports per side or fewer. All quoted throughput counts two operations per useful real MAC.

## Powered optical outputs

The most promising family keeps each input/output block in its own set of DFG waveguides, sums the outgoing fields once and uses a pumped nonlinear guide to restore each output rail. The 128-wide version fits one complete cell in the 50 mm² site budget. A third spatial rail supports a 192-wide cell near 95 mm². Its two-port cyclic sorters, 18 matrix guides and three optical output guides sustain 24.91 TOPS. Both designs return the entire field on the same native comb encoding they accept.

| Native matrix | Spatial rails × physical teeth | Largest sorter | Matrix + output guides | fJ/MAC, 96 vectors per W | fJ/MAC, fresh W | Field RMS, one / two stages | Lowest local gain | Cell area | Sustained TOPS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 × 128 | 2 × 68 | Fixed fanout | 8 + 2 | 6.37–6.46 | 11.41–11.51 | 8.8% / 14.0% | -0.09 dB | 48.8 mm² | 11.70 |
| 128 × 128 · alternate pump | 2 × 68 | Fixed fanout | 8 + 2 | 6.10–6.16 | 11.00–11.04 | 9.1% / 13.3% | -0.02 dB | 49.1 mm² | 11.70 |
| 192 × 192 | 3 × 72 | 2×2 | 18 + 3 | 5.83–5.92 | 11.91–12.02 | 9.6% / 13.6% | -0.06 dB | 95.0 mm² | 24.91 |
| 192 × 192 | 4 × 52 | Fixed fanout | 16 + 4 | 6.31–6.34 | 9.36–9.41 | 9.3% / 13.5% | +0.07 dB | 95.3 mm² | 8.69 |
| 256 × 256 | 4 × 72 | 2×2 | 32 + 4 | 4.66 | 9.09–9.15 | 8.3% / 12.6% | +0.06 dB | 155.1 mm² | 44.28 |
| 288 × 288 | 3 × 100 | 2×2 | 18 + 3 | 2.78–2.83 | 5.69–5.71 | 11.8% / 16.0% | -0.15 dB | 95.3 mm² | 40.66 |
| 288 × 288 · four dark slots | 3 × 100 | 2×2 | 18 + 3 | 3.14–3.15 | 5.86–5.92 | 10.5% / 14.4% | -0.07 dB | 93.8 mm² | 40.66 |
| 128 × 128 · modal guide | 2 × 68 | Fixed fanout | 8 + 2 | 12.71–12.96 | 31.02–31.37 | 10.4% / 13.9% | -0.22 dB | 44.6 mm² | 11.70 |

Energy includes electrical launch and replenishment of the supplied weight combs, cold weight fill over the stated use count, an independently recycled output pump with its electrical source loss, and switching into 50 Ω at the assumed 1 V. The high-frequency output pump can remain resident when W changes. The fresh column loads an independently generated matrix for every vector. Energy ranges cover both stages and the available independent test runs. The RMS and gain columns describe the 96-vector workload, using the worst reported cohort RMS and the lowest sampled clean field gain. Each stage has its own independent W. A dash denotes an unavailable independent test. All rows use projected matrix conversion except the row marked “modal guide,” which propagates a specified TE₀/TE₁ cross section and its matched passive return.

128×128 used 2 × 96 resident vectors and 4 changing matrices per stage. 192×192 used 4 × 96 resident vectors and 36 changing matrices per stage. 256×256 used 1 × 96 resident vectors and 20 changing matrices per stage. 288×288 used 1 × 96 resident vectors and 4 changing matrices per stage. These sample sizes refer to the alternate 128 pump, three-rail 192, four-rail 256 and four-dark-slot 288 rows respectively. [Per-cohort counts and sources](comparison.json)

The projected 256-wide cell exceeds the 100 mm² reference budget. The three-rail 288-wide cell increases capacity by carrying 96 coordinates per rail on 100 physical teeth. Its 50 visits per matrix guide use fewer physical guides than the four-rail 256. Its original time encoding exhibits larger field error. A second candidate reserves four dark time slots in the fixed native encoding to protect the switching interval. The machine-readable results give per-seed and per-workload evidence. [Same-width energy, density and part-count frontiers](pareto.csv)

The four-dark-slot 288×288 cell uses 203 pump addresses per guide over 5.05 THz. It earns 92.2 real MACs per matrix-guide traversal and delivers 0.433 TOPS/mm². At the upper observed energy it uses 262 pJ/vector and 0.91 pJ/output. The three-rail 192 uses 1.14 pJ/output. Increasing the comb width in this case saves energy per output as well as per MAC. The highest one-stage error across the 288-wide resident tests is 10.5%. [Independent 288-wide optical waveform test](parametric/size-refine-96-heldout.jsonl)

At the upper ends of the resident ranges, the 128-wide design costs **105.9 pJ/vector**, or **0.83 pJ/output**. The three-rail 192-wide design costs **218.2 pJ/vector**, or **1.14 pJ/output**. Its fJ/MAC falls as each output accumulates 192 terms. Its occupied-area density increases from 0.240 to 0.262 real TOPS/mm².

The 128-wide cell consumes 29.4 pJ for weights, 53.1 pJ for optical output restoration and 22.4 pJ for the switch terminations per vector. The 192-wide, three-rail cell consumes 79.1 pJ for weights, 88.9 pJ for optical output restoration and 47.8 pJ for the switch terminations. At a 10 fJ/MAC envelope the latter leaves about **51 mW** for everything outside this electrical ledger. Thermal control, laser idle power, clock synthesis, and the electronics that originally write the supplied optical masks would draw from that allowance. [Exact frozen settings and both workloads](comparison.json) · [Pump and gate ledgers](parametric/README.md)

At 128×128, changing the operating point of the same two-rail architecture yielded 6.10–6.16 resident fJ/MAC over 2 independent cohorts. At 192×192, four rails also give a useful fresh-matrix trade. They bring fresh energy below 10 fJ/MAC by reducing the pump reload cost. Their sustained throughput is 8.69 TOPS. Three rails yield 24.91 TOPS on comparable area. [Frozen settings, cohort sizes and error windows](comparison.json)

![Electrical energy contributions on the two workloads and sustained useful throughput versus occupied area](comparison.svg)

## What the guides compute

The three-rail 288×288 optical layout shows all nine block connections and expands one even/odd DFG guide pair. [Optical layout and Hankel sums](../../design/spatial-dfg288/optical-layout.svg)

With H spatial rails, F physical teeth per rail and d real coordinates per rail, the matrix has width Hd. Each of the H² input/output pairs has L nonlinear guides. A physical guide repeatedly applies a programmed Hankel map to a differently delayed copy of its input. The F distinct Fourier phases resolve entries that share a pump sum frequency. Their coherently accumulated outputs specify any dense F×F block. A rectangular isometry U embeds the desired matrix into this physical transform. Programming U W Uᵀ makes the two-beam conjugating DFG emit U W x for any real x. The fixed code concentrates optical energy away from the time when the switches change state. The next stage directly accepts that same U W x waveform. [Physical all-column checks, exterior frequencies and two-layer code checks](parametric/coded-port-basis.json)

For 192×192, each of three rails carries 64 independent real coordinates on 72 teeth at 25 GHz. Every input rail contributes to every output rail. Two matrix guides per pair each make 36 visits. Across 648 matrix-guide traversals this produces 36,864 useful MACs, or **56.9 MACs per traversal**. The 147 pump addresses on each guide cover 3.65 THz. The 18 simultaneous programmed spectra occupy 2,646 spatial-frequency slots. Across the 36 visits the supplied program occupies 95,256 complex tooth slots per matrix. The output pump guides earn zero extra MACs. The 128-wide circuit uses two rails, 68 physical teeth per rail, 34 visits and 60.2 useful MACs per traversal. At the same native 192 width, the four-rail, 48-coordinate alternative uses one guide per input/output pair and needs 52 visits. Its longer circulating word fits one stream in the lap. The three-rail design fits two streams and issues a finished vector every 2.96 ns. [192-wide holdouts](parametric/spatial-3x64-heldout.jsonl) · [128-wide holdouts](parametric/pilot-dense-stationary-edge.jsonl)

## How much spatial routing pays

This controlled 128-wide screen keeps both rails, 72 physical teeth per rail, source coefficient, gain and dense matrix draw fixed. More local lanes shorten the optical program and add guides, clock loads and optical routing. The schedule also has to clear and restart the circulating fields. The table shows the first 16-vector screen at each matched radix. The journal includes fixed fanout and port-loss controls at the same lane count.

| Local lanes per input/output pair | Physical wavelength sorter | Matrix guides | Laps | Cell area | TOPS | fJ/MAC | One / two stage RMS |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Fixed | 4 | 72 | 34.4 mm² | 2.81 | 5.76 | 10.0% / 15.4% |
| 2 | 2×2 | 8 | 36 | 49.0 mm² | 11.07 | 6.43 | 7.6% / 11.8% |
| 4 | 4×4 | 16 | 18 | 85.8 mm² | 21.56 | 9.20 | 7.9% / 12.0% |
| 8 | 8×8 | 32 | 9 | 142.3 mm² | 20.48 | 17.54 | 8.3% / 13.2% |

A single shallow Monarch product has rank-one subblocks after its shuffle. Eight rank terms suffice for the arbitrary 64-wide square case. In a coordinate version a small router gathers the input groups, and successive local DFG tiles cover all coefficients. In the strict 8×8 design, eight rails of eight teeth go through one 8×8 AWGR. Each of eight matrix guides computes one independently weighted 8×8 tile per visit and makes eight visits. This achieves 64 useful MACs per matrix-guide traversal. It uses 132 pump teeth per site-slot and 237 addresses across the chip, spanning 5.90 THz. A ten-port logical router was also evaluated as five 2×2 and two 5×5 physical devices. [Rank, shuffles and local layouts](monarch/README.md) · [Program counts and independent holds](monarch/shortlist.json)

## Other architectures

| Architecture | N | Area | TOPS | Resident fJ/MAC | Fresh fJ/MAC | RMS, one / two | Ledger |
|---|---:|---:|---:|---:|---:|---:|---|
| Four-guide control | 64 | 39.2 mm² | 6.83 | 8.35–8.71 | 22.36–22.95 | 10.2% / 14.1% | Weight + incremental SOA |
| Native eight-rail 8×8 tile | 64 | 73.8 mm² | 9.10 | 6.21–6.54 | 13.07–13.64 | 12.5% / 20.1% | Weight + incremental SOA |
| Two-quadrature 256 | 256 | 94.1 mm² | 27.74 | 4.02–4.03 | 9.47 | 14.0% / 17.7% | Weight + incremental SOA + gates |
| Traveling 128 with optical restoration | 128 | 95.8 mm² | 11.89 | 7.62 | 14.21 | 10.1% / 14.5% | Both pumps + gates |
| Traveling 128 with carrier-current model | 128 | 33.5 mm² | 6.69 | 14.50–14.51 | 25.69–25.71 | 11.9% / 18.2% | Weight + current + gates |

The I/Q design places two independent real coordinates on each tooth and realizes an arbitrary real map by combining two independently programmed complex branches. Its locked 256-wide setting uses 16 matrix guides, two fixed-tone DFG guides and two semiconductor optical amplifiers. The incremental energy entry prices extracted signal and spontaneous emission. Some I/Q residence records measure RMS over the native word. The true-fresh 96-matrix test measured 10.4% / 14.5% in the word and 13.8% / 17.1% over the wider 3T record. The idealized full carrier supply on the same hardware costs about 8.6 fJ/MAC including 1 V gates. Finite current pulses, amplifier phase chirp, terminal switching and static power materially affect this comparison. A commodity fixed semiconductor bias is too large for many of these cells. A measured QD-SOA noise figure establishes no independent evidence for achieving the modeled gain on the remaining milliwatt budget. The four-guide fresh control reprices its held program at one use. The local 8×8 fresh entry here comes from its separate changing-matrix stream. Its 96-input cold-launch control holds W fixed. The new optically restored fresh entries change the physical program on each input. [Actual fresh local matrices](monarch/genuine-fresh-stream.jsonl) [I/Q operating points and carrier budget](modes/curated-shortlist.json) · [Complete current model](carrier-gain/README.md)

Two counterpropagating blocks can share one PPLN waveguide. The nominal 128-wide physical case uses four matrix guides and can compute 64 real MACs per direction, or 128 per simultaneous use of one guide. An independent two-ended physical-bus replay gave 8.46–8.57 incremental fJ/MAC and 9.0% / 12.9% RMS. The analogous projected six-guide 192-wide design reaches 22.34 TOPS on 42.46 mm² at 2.52–2.58 incremental fJ/MAC, 9.3% / 13.5% RMS on 96 inputs. Its ideal scalar matrix slope and incremental semiconductor amplifier ledger make it a separate component-efficiency candidate. Electrode timing, backscatter, phase matching of unwanted terms and differential group delay limit the speed and yield. A serial product of repeated Hankel factors also remains in the comparison. The archived 128-wide product uses 66 visits and 255 programmable teeth, at about 129 partial fJ/MAC on its balanced-FWM budget. Dense inversion in that baseline was independently tested at N=8. [Reciprocal and one-way modal comparison](fabric/family-comparison.json) · [Repeated-Hankel control](control/repeated-hankel.json)

## Matrix capacity and area

The table below uses the same powered-pump and 1 V switch ledger for the 96-vector workload, and requires the observed worst cohort to stay within 10% / 15% one- and two-stage RMS and −0.1 dB sampled local gain. These are reporting bands. The comparison files also retain less accurate designs, slightly lower gains and cells above 100 mm². A 1.10× area allowance tests how much the answer depends on optimistic site packing.

| Area budget | Applied area multiplier | Largest single N | Best installed TOPS | Complete cells providing that throughput |
|---:|---:|---:|---:|---|
| 50 mm² | 1.00× | 128 | 11.70 | 1 × Alternate coded stationary 128 |
| 50 mm² | 1.10× | — | — | No tested configuration met this combination |
| 100 mm² | 1.00× | 192 | 24.91 | 1 × Coded stationary 3 rails × 64 coordinates |
| 100 mm² | 1.10× | 128 | 11.70 | 1 × Alternate coded stationary 128 |

Throughput is the sum across independently operating complete cells. The largest native matrix counts the independent coefficients of one programmable device. Unoccupied area can be filled with a different proven cell where one fits. Photonic area includes on-chip routing, optical registers, guides, filters, gates and pump landings. External fiber storage occupies package space. For separate physical controls, closing all eight one-way 128-wide rings in their own racetracks required about 111 mm² versus a 36.6 mm² occupied-site estimate. Four reciprocal rings required about 64 mm² versus 28.5 mm². The 192-wide coupon using a 1.25 mm gate cost 48.4 mm² by occupied sites and 162.8 mm² by independent closed-ring rectangles. Other multipliers can fill some of the enclosures if an array floorplan permits. [Closed return geometries](fabric/closed-return-layouts-v2.jsonl) 

The near-cutoff TE₁ passive return also needs special bend routing. Its weakly confined narrow segment must remain straight in the current design, with larger-radius turns in the wider section. A separately costed, bend-free 128-wide alternative uses four straight guides with coated end facets and tapered mode selectors. Its 41.0–49.7 mm² estimate includes its end structures. With the additional optical access loss it reached 12.41 TOPS, 12.19–12.40 incremental fJ/MAC and 13.2% / 19.5% RMS at 96 reads. The results use estimated geometry ahead of foundry placement and full-chip electrical extraction. [Straight four-guide return](fabric/facet-taper-priced-96.jsonl) · [Per-objective frontiers](fixed-area.csv) · [Mixed-cell packing and routing-area sensitivities](mixed-area.csv) · [Separate geometry-only limits](fabric/duplex-capacity-census.json)

## Physical checks that change the decision

The following joint screens propagate a specified TE₀/TE₁ matrix guide, solve a passive return for the longer gate, integrate a voltage-priced RF waveform, and retain the optical output pump. The electrode column gives length in mm, the number of sections on its RF line, the lap in ps, and the number of interleaved streams. Each displayed point balances modeled energy and error within that width. These are short screens on component models. [Joint stress results and source keys](stress-summary.json)

| Matrix | Electrode and clock | Vectors | Area | fJ/MAC | One / two stage RMS |
|---|---|---:|---:|---:|---:|
| 128 × 128 | 10,1,200,2 | 8 | 68.5 mm² | 30.6 | 14.8% / 20.0% |
| 192 × 192 | 7,2,200,2 | 8 | 144.9 mm² | 34.1 | 14.4% / 19.6% |

Separate 12-vector material screens retain the compact 1 V switch assumption. A three-rail 192-wide TE₀/TE₁ case used 15.2–15.5 fJ/MAC at 11.1% / 16.2% error. The three-rail 288-wide circuit on its initial encoding used 24.0–24.1 at 18.0% / 24.5% under the corresponding optical model. The wider comb places many more pump–signal pairs away from the best phase-matched frequency. These cases give concrete material targets for the scalar-coefficient projections. [Frequency-dependent material replays](stress-summary.json)

Near-unity local gain is compatible with increasing field error over a chain. A four-stage, 128-wide modal control accumulated about 9.8%, 13.8%, 17.5% and 19.9% RMS through four independent matrices. Eight-stage controls in the local-tile study reached roughly 34–45%. These runs measure separate hardware families and illustrate the additional precision constraint on deep optical chains. [Four-stage port replays](modes/cascade-and-stress.jsonl) · [Eight-stage local tile](monarch/eight-stage-iq.jsonl)

- **Switch voltage and accumulated loss.** The nominal compact switch assumes 1.9 mm length, a 1 V swing and ps-scale transitions together. A fabricated 5 mm TFLN phase modulator with a 2.2 V·cm voltage–length product requires about 4.4 V. A longer electrode reduces voltage and consumes lap flight, incurs optical loss and changes packet timing. The RF sweep solves propagation and common-waveform predistortion for one to eight loads, prices the RF source at 65% wall efficiency and charges both optical deskew paths. An operating point reporting 6 fJ with the nominal gate cannot inherit that value with a different gate. [Matched RF and optical replays](parametric/rf-search-heldout.jsonl) · [Electrode area and voltage trade](fabric/electrode-length-trade.json) · [Fabricated TFLN modulator](https://doi.org/10.1002/adpr.202200216)
- **Mode overlap, return loss and pump lifetime.** The 128-wide TE₀/TE₁ row includes a specified active length, wavelength-dependent phase matching, passive return segments, and accumulated dispersion. The independent output guide still uses a projected SHG coefficient. The material and waveguide process, gate and packaged return have yet to be combined in a device. The same projected 128 circuit rises to about 11.6 fJ/MAC at the archived matrix coefficient and 14.1 at 4.5 dB return loss. A 384-vector run of the projected compact cell used 6.21–6.24 fJ/MAC. A 576-vector sequence that changed W every 96 vectors used 6.38–6.39 fJ/MAC. Depletion and round-trip loss still consume energy on each read. [Actual pump-residence sequences](stress-summary.json) [Coefficient and return sweeps](parametric/technical-operating-stationary-edge.jsonl) · [Physical guide replay](parametric/material-matched-heldout.jsonl) · [Computed fiber return on the actual mask](fabric/physical-fiber-ledger.json)
- **Optical accuracy has an operating range.** Full-record error includes the intended 40 ps word and both adjacent 40 ps windows in the powered family. A legal orthogonal matrix and signed input that concentrate the optical field caused about 32% / 49% error in the direct 68-tooth implementation. A second, norm-preserving stress that concentrates the vector on one optical rail exceeded 50% RMS at nominal brightness. A pulse-localized coordinate basis improves this test. It cannot establish a uniform accuracy bound for every W and input amplitude. Full bases, finite pump coefficient resolution, named matrix families and shared-clock tests are available. [Signed challenge and complete basis](parametric/direct-stress-stationary-edge.jsonl) · [Native pulse comparison](parametric/nyquist.jsonl) · [Shared-clock optical replays](parametric/full-residence-clock128.jsonl) · [Finite weight precision](parametric/compact-source-precision.jsonl)
- **Source and calibration boundary.** The primary designs accept prepared complex weight spectra and a native-coded input comb. Eight simulated calibration vectors per matrix set rail gains on the main 128 and 192 settings. A physical calibration that consumed those vectors would cost both clock slots and energy. The remaining overhead before 10 fJ/MAC can be divided among the programmed addresses. At 96 uses the three-rail case has roughly 150 fJ per written complex pump-tooth slot left for all source programming if every other unpriced rail consumed zero. Some competitors also require larger calibrations. The fourier and nonlinear propagation code is available for a supplied dense matrix. [Compiler and physical field propagation](parametric/stationary_edge.py) · [Monarch probe occupancy](monarch/calibration-occupancy.json)

If the eight gain probes per independent W must be sent through the device, 96 useful vectors use 104 issue slots and a single useful vector uses nine, before any additional write time. The offline compiler in the main table does that work on a model. Its computing energy and the cost of writing already-supplied spectra are outside the estimate.

Each test uses a new matrix on every input and disables the per-matrix rail-gain fit on the frozen device. The optical pump return still uses the compiler’s predicted mean field. The comparison isolates the gain-fit assumption on prepared optical weights. [Fresh matrices without gain probes](stress-summary.json)

| Width | Fresh matrices per stage | Fresh fJ/MAC | Whole-record RMS, one / two | Minimum sampled local gain |
|---:|---:|---:|---:|---:|
| 192 | 4 | 12.45 | 11.6% / 19.9% | +0.43 dB |
| 256 | 4 | 9.23 | 9.2% / 15.0% | +0.24 dB |
| 288 | 4 | 5.90 | 9.4% / 15.0% | +0.22 dB |



Each principal router stayed within the requested 8×8 preference. A characterized 8×8 device and a separate published 32×32 demonstration illustrate the range of the literature. The search charges the modeled pitch-specific loss, crosstalk and area. An eight-port coarse-grid device supplies only partial evidence for the proposed fine-pitch component. [Characterized 8×8](https://iris.polito.it/handle/11583/2972259) · [32×32 demonstration](https://pubmed.ncbi.nlm.nih.gov/37157298/)

The research tracks iterated on guide routing, spatial and spectral encoding, rank completion, pump reuse and the mechanism that restores the optical output. The selected primary journals contain 119,891 numerical records, including repeated tests and rejected settings. Geometric enumeration and most independent holdouts are additional. [Iteration record](campaign.md) · [Scope and metric definitions](comparison-method.md) · [Timestamped run index](run-index.json) · [Cross-checks on throughput, radix, electrical energy and basis errors](validation/comparison-audit.json)
