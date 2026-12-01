# 64 × 64 Fourier MVM multiplier

[Four-page optical layout, PDF](fourier-mvm-64-layout.pdf) · [Complete multiplier, editable SVG](fourier-mvm-64-layout.svg) · [SFG and weight store](fourier-mvm-64-layout-sfg.svg) · [DFG readout](fourier-mvm-64-layout-dfg.svg) · [Branch phase register](fourier-mvm-64-layout-register.svg)

![All eight SFG branches between the input fan-out and coherent idler combiner, followed by the shared DFG readout.](fourier-mvm-64-layout.png)

The multiplier accepts a new 64-tooth vector on each 1 ns issue cycle. Eight folded sum-frequency-generation (SFG) guides apply 64 independently programmed Fourier masks. A single difference-frequency-generation (DFG) guide converts the result back to the 64 input carriers. One matrix–vector product earns 4,096 useful real MACs irrespective of how long the weights stay in memory. A 256-vector run with the same matrix earns **1,048,576 MACs**. At the 1 Gvector/s benchmark this is 4.096 TMAC/s per stage, or 0.455 TMAC/s per installed nonlinear guide. The three simulated input streams are independent trials of the same chip.

| Implementation estimate | Result per 64 × 64 MVM stage |
|---|---:|
| Optical footprint, including bare amplifier dies | 195 mm² nominal (69–408 mm² geometric sensitivity) |
| 256-vector run, 25% work tap, four mask-bank loads | 9.49–9.82 core fJ/MAC |
| 256-vector run, 25% work tap, three loads spaced 86 vectors apart | 9.72–10.04 core fJ/MAC |
| Same run with a 5.92 pJ/vector control and standby allowance | 10.94–11.26 fJ/MAC |
| 256-vector run, 10% work tap, one mask-bank load | 14.02 core fJ/MAC |

The energy figures use simulated, calibrated components and a 0.1 dB common pump-return target. The 25% and 10% rows are separately tuned operating points on matrix pairs 101 and 159, respectively. Each listed run has nonnegative sampled gain and at most 10% aggregate two-stage output RMS. The area and energy assumptions have yet to be demonstrated together.

## Following one vector and its weights

1. **Input and distribution.** The incoming field has 64 teeth at 25 GHz spacing near 1540 nm in a 40 ps window. A gated tap and 40 ps delay copy a 4.375 ps guard onto the internal packet. Seven balanced couplers distribute it across eight branches. Each branch processes the full input vector.
2. **Shared nonlinear calculation.** Branch $b$ applies masks $8b$ through $8b+7$. Each 127-tooth pump near 860 nm encodes complex coefficients along the matrix diagonals. The data and the raw 190-tooth idler return through different gated paths. The idler advances 0.625 ps relative to the data on each lap. The resulting tooth-dependent phases and the eight branch registrations allow Fourier inversion to recover an arbitrary programmed matrix. The SFG bank performs 64 visits per vector, averaging 64 useful MACs per encounter. [Programming rule and basis checks](fourier-mvm-128.md#how-the-masks-produce-an-arbitrary-matrix) · [Width-64 ideal basis verification](../results/multiplier-3h/post-window-width/fourier64_basis.json)
3. **Weight memory.** Each branch has a 1 ns pump circuit with eight distinct mask packets in eight positions of a 17-slot timing grid. A 25:75 coupler sends working light through the SFG guide. The separated, filtered residual returns to a matching coupler. The other arm applies calibrated gain and phase before recombination. A load/hold switch admits the original masks or a refresh of the same matrix. The chip thus stores 64 distinct mask packets in eight physical loops. A hundred independent vectors can use the same loops.
4. **Coherent accumulation.** A cyclic time register aligns each branch's Fourier phases while keeping its 40 ps output window coincident with the others. Seven balanced combiners sum the fields. One band selector passes the middle 64 useful idler teeth near 552 nm and rejects the sidebands. The filters need controlled complex transfer across the selected band and rejection at the neighboring 25 GHz teeth.
5. **Return to the input format.** The DFG guide sees the selected idler, one fixed read tone and the developing native output on five visits. A wavelength separator and timed gates recirculate all three fields on visits 1–4, then release the native output to its gain stage. The resulting signed field has the input's carrier grid, order, 25 GHz spacing, phase convention and 40 ps window. Only the weight bank carries the matrix.

Both nonlinear loops have a 352.94 ps lap. At group index 2.2 this is 48.1 mm total path, with the SFG idler taking an 85 µm shorter equivalent route per lap. The time from the first to last SFG encounter is 2.471 ns, and from first to last DFG encounter is 1.412 ns. The terminal therefore holds **two read-tone packets in the same guide circuit**. The final residual takes a 588.24 ps return (80.2 mm equivalent optical route at that group index) and meets vector $n+2$. This corrects the earlier energy model's reuse of vector $n$'s final DFG pump on vector $n+1$. The energy accounting below includes both initial tone fills. Total internal loop waiting is 3.882 ns per vector before straight-through propagation and registration. Independent vectors overlap in flight.

## Passing hundreds of independent vectors

Matrix lifetime and optical-packet lifetime are separate. The same matrix can stay programmed for all 256 inputs while its optical masks are restored partway through. In the following controlled comparison the circuit uses one pair of dense signed matrices, two cascaded stages, three independent input streams, 25% work taps, nominal 28 dB output gain and 0.1 dB common SFG storage loss. The DFG hold loss is 0.8 dB. These first three rows use the exact mathematical branch phase operation to isolate the effect of weight reuse.

| Vectors per stream | Optical mask-bank loads | Electrical core fJ/MAC, stage 1 / 2 | Two-stage field RMS | Weakest stage gain |
|---|---:|---:|---:|---:|
| 64 | 1 | 7.35 / 7.45 | 9.83% | +0.008 dB |
| 256 | 1 | 6.55 / 6.61 | 11.84% | −0.456 dB |
| 256 | 4, one every 64 vectors | 7.30 / 7.48 | 9.83% | −0.086 dB |

The 256-vector single-fill run first crossed the separate 5% weight-field error criterion on read 106 in stage 2 and read 160 in stage 1. Its final-quarter output RMS was about 14.3%. With four loads the worst mask errors were below 3.5% in both stages. At the 64-vector point the SFG initial-fill contribution alone was about 0.96–1.00 fJ/MAC. Amortizing the same fill over 256 inputs lowers it to about 0.24–0.25 fJ/MAC. The bypass amplifier, read tone and native output gain still consume energy on every vector. [Long input sequences and first threshold crossings](../results/multiplier-3h/post-window-width/fourier64-long-residency.json)

With the explicit finite registers and the **same 25% tap**, a full optical refresh every **86 vectors** required three loads over 256 inputs. At 25.5 dB nominal gain with +0.207/+0.307 dB stage margins, it cost **9.72 / 10.04 fJ/MAC** with **9.67%** two-stage field error and **+0.005 dB** weakest gain. Peak mask errors were 3.18% and 4.20%. Extending the interval to **96 vectors** at 25 dB nominal gain cost **10.48 / 10.90 fJ/MAC**, with +0.028 dB minimum gain and 10.34% two-stage output error. The acceptable refresh interval depends on output precision as well as the stored masks. [86-vector refresh interval](../results/multiplier-3h/post-window-width/fourier64-reg-edge1.5-loss0.03-er40-seed101-n256-wloss0.1-tap0.25-reseed86-gain25.5-trim0.207-0.307.json) · [96-vector refresh interval](../results/multiplier-3h/post-window-width/fourier64-reg-edge1.5-loss0.03-er40-seed101-n256-wloss0.1-tap0.25-reseed96-gain25-trim0.22-0.41.json)

**A full 256 vectors from one weight fill is possible in the model.** I changed the two matched SFG pump couplers to a 10% work tap and 90% bypass. On matrix pair 159, the finite-register circuit completed the entire sequence with peak mask errors of **3.08% and 4.42%**. The output had **9.9975%** aggregate two-stage RMS and **+0.0086 dB** minimum sampled gain. The two stages each cost about **14.02 fJ/MAC**, or **57.4 pJ/vector**, before control overhead. A 10% tap stores ten working pulses' worth of light per mask, so the amplifier spends more maintaining it. This operating point gives hundreds of reads per optical fill with very little precision margin. [256-vector single-fill finite-register run](../results/multiplier-3h/post-window-width/fourier64-reg-edge1.5-loss0.03-er40-seed159-n256-wloss0.1-tap0.1-reseed0-gain26-trim0.21-0.39.json)

## Optical connections for the phase register

![Two electro-optic switches route the packet head and tail through different optical delays and recombine them into one output window.](fourier-mvm-64-layout-register.png)

The compiler's branch endpoint is $e=8b+7$. A circular shift of $s=e(40/64)$ ps on a 40 ps packet supplies precisely the phase factor $\exp(-2\pi i k e/64)$ on tooth $k$. Use a timed optical demultiplexer and multiplexer. Send the head of length $40-s$ through a path with delay $s+40$ ps, and send the tail of length $s$ through a path with delay $s$ ps. The tail arrives at the start of the common output window, followed by the head. Align the optical carrier phase of both paths and trim each branch to the common combiner. All eight branches have the same nominal 40 ps added window latency, plus common switch and routing flight.

This connection introduces a bandwidth requirement. The shortest head or tail is **0.625 ps**. A 12 ps transition spreads across the full shortest segment. The register model includes the finite field transmission of the two switches on the accepted temporal window and lets the mask compiler compensate reproducible attenuation. It assumes the raw packet is isolated at release and that rejected time slots stay out of the DFG input. The input guard also assumes a 1.5 ps control edge. With a 12 ps register edge, recompiling the masks and using 27 dB nominal output gain gave 9.34–9.52 fJ/MAC, 9.22% two-stage error and +0.010 dB minimum gain on 64 vectors. This is a test of the accepted window under the assumed isolation and calibrated transfer. A representative programmable lithium-niobate MZI measured 0.15 dB insertion loss and 160/120 ps rise/fall times. The multiplier assumes substantially faster edges and lower loss across different optical bands. [Finite-window register model](../results/multiplier-3h/post-window-width/fourier64_register.py) · [12 ps register sensitivity](../results/multiplier-3h/post-window-width/fourier64-reg-edge12-loss0.03-er40-seed101-n64-wloss0.1-tap0.25-reseed64-gain27-trim0.13-0.18.json) · [Measured MZI array](https://doi.org/10.1103/PhysRevResearch.5.033206)

## Electrical energy boundary

**For the 25% circuit as drawn**, a 256-vector run with a full optical refresh every 64 vectors gave **9.49 and 9.82 fJ/MAC**, or **38.88 and 40.21 pJ/vector**, in the two stages. The finite 1.5 ps register edges, 0.03 dB per register gate, 40 dB extinction and two interleaved DFG pump histories are included. At nominal 26 dB native gain with +0.19/+0.30 dB margins, the two-stage output error was **9.77%** and the minimum sampled stage gain was **+0.017 dB**. Both banks stayed below 3.4% mask error. The first stage spent 1.68 fJ/MAC on weight seeds, 3.30 on bypass gain, 1.02 on the DFG tone and 3.49 on native output gain. It leaves 2.08 pJ/vector for all additional electrical overhead before reaching 10 fJ/MAC. The second stage leaves 0.75 pJ/vector. [256-vector finite-register simulation](../results/multiplier-3h/post-window-width/fourier64-reg-edge1.5-loss0.03-er40-seed101-n256-wloss0.1-tap0.25-reseed64-gain26-trim0.19-0.3.json)

The core energy includes the cold optical weight fills, stimulated and in-band spontaneous light added by the bypass amplifiers, fixed-tone launch and refill, and the native output amplifier under load. The estimate assumes prepared optical inputs and weights, 4× the archived useful nonlinear conversion slope, a 25% source efficiency, 20% incremental pump-amplifier efficiency, ideal work-arm mode recovery, phase-matched returns, and calibrated gains per resident matrix. It excludes fixed amplifier bias and standby above the incremental model, electrical clocks and drivers, phase locking, input synthesis, external matrix preparation and calibration. The gain figures are the minimum sampled projection onto the desired field, across two stages. The precision figures are aggregate two-stage field RMS on normalized dense inputs. Gain and trim choices use these sample sets. Other matrices and longer cascades require separate verification.

**Control with the same finite registers.** Feeding a weak, clean replica into each returned SFG mask every vector, with the same 0.1 dB return and independently tuned native gain, gave **7.55 / 7.80 fJ/MAC** on the same 256 vectors. Two-stage RMS was 9.79% and minimum sampled stage gain was +0.034 dB. This control pays for the optical replenishment at the assumed source efficiency. Against the 25% circuit refreshed every 64 vectors, bypass storage would need to eliminate roughly **8.0–8.2 pJ/vector** in additional electrical waveform generation or delivery, net of its own additional controls, to become the lower-energy implementation on these settings. Both can reuse a digital matrix program until the matrix changes. [Matched coherent-refill control](../results/multiplier-3h/post-window-width/fourier64-reg-edge1.5-loss0.03-er40-seed101-n256-wloss0.1-coherent0.8-gain26.5-trim0.165-0.24.json)

The component drawing makes the missing power budget countable. For one explicit clock waveform, the SFG signal gates use 192 electrical transitions per vector, the DFG signal and pump gates use 36, the input guard uses two and the cyclic registers use 32. Pulsing one seed selector per mask adds 128 transitions per full bank load. The eight bypass trims have a total of 64 complex slot settings per vector. Correlated gates can share clock signals. The energy per driven load and any power to hold it remain physical costs. At 1 Gvector/s, every **additional 1 mW per stage adds 1 pJ/vector, or 0.244 fJ/MAC**.

**Return loss dominates the tapped storage budget.** Holding the same 64 vectors, matrix pair, 25% tap, 1.5 ps register edges and output gain settings fixed, changing the common weight-return loss from **0.1 to 0.3 to 0.8 dB** moved the core from **7.50–7.59 to 11.40–11.61 to 22.10–22.62 fJ/MAC**. A lower-loss common path benefits every stored photon on every cycle. A 25% power tap needs four times the optical working energy in the reservoir. [0.3 dB return](../results/multiplier-3h/post-window-width/fourier64-reg-edge1.5-loss0.03-er40-seed101-n64-wloss0.3-tap0.25-reseed64-gain28-trim0.1-0.16.json) · [0.8 dB return](../results/multiplier-3h/post-window-width/fourier64-reg-edge1.5-loss0.03-er40-seed101-n64-wloss0.8-tap0.25-reseed64-gain28-trim0.1-0.16.json)

For example, the 64-vector register run with 1.5 ps control edges and 0.03 dB insertion loss per register switch uses **7.50 / 7.59 fJ/MAC**. Its SFG seed, SFG amplifier, DFG tone and output amplifier in stage 1 cost 1.02, 1.99, 1.06 and 3.43 fJ/MAC respectively. Its 9.82% two-stage error and +0.006 dB minimum sampled gain include the finite register transmission. An illustrative allowance of **10 fJ per binary transition, 20 fJ per complete complex slot command and 2 mW total additional fixed power** brings this point to **8.95 / 9.04 fJ/MAC**. At 50 fJ, 100 fJ and 10 mW, it costs **14.73 / 14.82 fJ/MAC**. For the 256-vector, 25%-tap result above, the first allowance adds 5.92 pJ/vector and gives **10.94–11.26 fJ/MAC**. Both examples assume an already programmed mask source. A measured mask-loading cost can be charged per bank load, and a separate matrix-programming cost once per new matrix. These examples specify the electronics required to make a design competitive. Actual wall energy needs measurements of those rails and the optical losses on the assembled circuit. [Energy calculator](../results/multiplier-3h/post-window-width/fourier64_layout_energy.py) · [Finite-register results and electrical ledgers](../results/multiplier-3h/post-window-width/fourier64-layout-performance.json) · [64-vector finite-edge run](../results/multiplier-3h/post-window-width/fourier64-reg-edge1.5-loss0.03-er40-seed101-n64-wloss0.1-tap0.25-reseed64-gain28-trim0.1-0.16.json)

## Footprint per multiplier

| Layout allocation | Nominal area |
|---|---:|
| Nine periodically poled guides, 63 switching functions, nine gain dies, eight bypass trims, eight branch carrier trims, wavelength filters, couplers and monitoring sites | 106.6 mm² |
| Folded optical delays, including the 1 ns weight stores and the two arms of each branch register | 43.7 mm² |
| Interconnect, access and clearance allowance | 45.1 mm² |
| **Total optical assembly including bare gain dies** | **195.4 mm²** |

The 195.4 mm² estimate allocates **63 mm² to 63 physical switch sites** before routing clearance. Each SFG branch uses four data/idler routing switches, one weight load/hold switch and two phase-register switches. Six DFG switches and one input guard are shared. With $B$ branches the drawing uses $7B+7$ switches and $B+1$ nonlinear guides.

Holding eight visits per branch would require 16 branches and 119 switches at width 128. That scaling choice violates the sublinear part-count requirement. Holding eight branches gives eight visits per branch at width 64 and sixteen at width 128, with 63 switch sites in both cases. Each balanced optical tree also stays at seven couplers. The design still requires $N$ distinct mask packets with $2N-1$ teeth each. Their bandwidth and timing constrain the supported width and vector rate. Longer optical delays can also increase area. The quoted footprint applies to width 64. The broadband filters inside the multiplier still require an internal device count. The weight-comb source is external to this boundary. [Part-count requirement](../README.md#scaling-a-full-width-design)

The nominal allocation is approximately **14 × 14 mm** in equivalent square area. It uses 5 mm nonlinear sections, 4 mm × 0.25 mm sites for the EO switch functions, 15 µm delay-track pitch, 250 µm minimum bend radius and 30% routing clearance. At assumed group index 2.2 the full 1 ns weight loop is 136 mm long. Time-multiplexing eight weights in each loop keeps the eight storage delays independent of the number of input vectors. The ledger counts about **1.82 m** of folded passive waveguide across the complete stage. Geometry sensitivity is **69–408 mm²**. Adding a separate example bare driver die for each of the 63 switch functions raises the nominal side-by-side allocation to about **341 mm²**, before clock distribution, cooling, packaging or external light and weight-preparation sources. Shared drivers and co-packaging would change this figure. The size estimates come from component sites and optical delays. Foundry routing remains to be verified. [Area calculator](../results/multiplier-3h/post-window-width/fourier64_footprint.py) · [Complete part, path and source ledger](../results/multiplier-3h/post-window-width/fourier64-footprint.json)

The area and loss assumptions need to hold on the **same** chip. The 0.1 dB target covers a whole 860 nm pump return. Chauhan et al. inferred 2 dB/m propagation loss at 802 nm on a different low-loss platform with millimeter-scale bends. Using the illustrative weak-confinement group index and that loss density gives approximately 0.37 dB for one 186 mm common delay, before its couplers and interfaces. A co-wound large-radius version of the eight common weight delays raises the area estimate to roughly 399 mm². Ekici et al. measured 0.89 dB per 103 ps and 1.29 dB per 198 ps in active telecom buffers. The assembled circuit still needs loss, bend and timing measurements at the operating wavelengths. [Low-loss near-visible routing](https://doi.org/10.1364/OE.448938) · [Active telecom buffer](https://doi.org/10.1002/qute.202300195)

## Two-branch layout

![Two 32-visit SFG branches, their tapped pump stores, coherent combining and the five-visit DFG loop that produces the native output comb.](fourier-mvm-64-two-branch.png)

Both branches receive all 64 input teeth. Branch A applies Fourier masks 0–31 and branch B applies masks 32–63. Each 127-tooth weight packet programs one SFG visit. Each guide accumulates a partial result spanning **all 64 outputs**. Two phase registers shift the 40 ps packets by 19.375 and 39.375 ps, with matched output arrival times. One balanced coupler adds the fields. A filter selects the middle 64 idler teeth and one five-visit DFG guide returns them to the 64 native carriers. A native-band output amplifier supplies gain before handoff. The weak-conversion calculation reproduced every matrix column with relative field error below $3.5\times10^{-14}$ for a dense signed-real matrix and a dense complex matrix. [Editable circuit drawing](fourier-mvm-64-two-branch.svg) · [Basis and phase checks](../results/multiplier-3h/post-window-width/fourier64-two-branch-basis.json)

| Per 64 × 64 stage | Eight branches, resident masks | Two branches, resident masks | Two branches, masks supplied every visit |
|---|---:|---:|---:|
| SFG visits per guide per vector | 8 | 32 | 32 |
| SFG + DFG guides | 8 + 1 | 2 + 1 | 2 + 1 |
| Physical switches / gain dies | 63 / 9 | 21 / 3 | 19 / 1 |
| Device sites | 106.6 mm² | 36.1 mm² | 28.9 mm² |
| Folded delays | 43.7 mm² | 23.6 mm² | 10.5 mm² |
| Interconnect and clearance | 45.1 mm² | 17.9 mm² | 11.8 mm² |
| **Nominal optical footprint** | **195.4 mm²** | **77.5 mm²** | **51.3 mm²** |
| Scheduled vector rate | 1.0 Gvector/s | 0.4 Gvector/s | 0.4 Gvector/s |
| Scheduled useful MAC/s | 4.096 T | 1.638 T | 1.638 T |

With resident masks, the two branches save **60.3% of the nominal area**. They also give up 60% of the scheduled throughput, leaving about 21 GMAC/s/mm² in both layouts before imposing a precision threshold. Each mask bank still holds 32 packets and its entire circuit takes 2.5 ns. The nominal length of the common passive return is 329 mm per branch. The two common returns occupy 13.1 mm² before clearance. Meeting the assumed 0.1 dB whole-loop loss would require less than 0.304 dB/m propagation loss if any budget is needed for other components. The eight-branch device dimensions, bend radii, pitch and routing allowances were used throughout. The compact and loose geometry assumptions give 28.9 and 159.5 mm² for the two-branch resident layout. These are footprint reservations before driver electronics, packaging and external sources. [Footprint, parts and timing ledger](../results/multiplier-3h/post-window-width/fourier64-two-branch-footprint.json) · [Area calculator](../results/multiplier-3h/post-window-width/fourier64_two_branch_footprint.py)

The 51.3 mm² option assumes two working masks arrive on their optical ports at every scheduled pair of SFG visits, averaging 12.8 billion mask packets/s per branch. The separated spent pumps go to dumps, so the two long weight stores, their load/hold switches, bypass amplifiers, trims, filters and tap/return couplers can all be removed. At the same 28 dB nominal gain, this variant gave 20.36% two-stage field RMS and −0.082 dB minimum projected gain. The local DFG tone and native output amplifier cost 4.50–4.72 core fJ/MAC together. The arriving SFG masks supplied a separate 12.75–13.60 **optical** fJ/MAC. Pricing their optical power at the same 25% source efficiency gives **55.74–58.90 electrical fJ/MAC** including those masks, before controls and fixed amplifier bias. [Directly supplied mask test and energy breakdown](../results/multiplier-3h/post-window-width/fourier64-two-branch-direct-masks.json)

The 400 Mvector/s operating point comes from allowing time for 32 mask encounters plus clearing. The native and idler returns differ by 0.625 ps per lap. After 31 returns the required guard is 19.375 ps, giving 59.375 ps per guarded packet. With 12 ps gate settling and 34 slots in 2.5 ns, the modeled timing margin is 2.15 ps. SFG visits span 11.40 ns and the five DFG visits span another 1.28 ns. Independent vectors overlap in flight. The DFG tone can serve the next vector after a 1.218 ns hold. [Collision-checked calendar](../results/multiplier-3h/post-window-width/fourier64-two-branch-footprint.json)

At the matched 28 dB amplifier setting, the two-branch circuit gave **21.46% two-stage field RMS**, **−0.163 dB** minimum sampled projected gain and **14.57 / 14.11 core fJ/MAC** in stages 1 and 2. The eight-branch baseline gave **9.82%**, **+0.006 dB** and **7.50 / 7.59 core fJ/MAC**. The runs used the same dense matrix pair, 64 independent input vectors per stream, three streams, 25% pump tap, 0.1 dB complete weight return and 4× archived conversion slope. Each two-branch signal return costs about 0.48 dB on the data or 0.58 dB on the idler. That gives about 14.9 dB over the 31 data returns and 18.0 dB on an idler contribution from the first visit. Later idler contributions see fewer returns. Both energy estimates exclude control electronics, fixed amplifier bias and calibration. [Loaded two-branch run](../results/multiplier-3h/post-window-width/fourier64-two-branch-loaded.json) · [Matched eight-branch run](../results/multiplier-3h/post-window-width/fourier64-reg-edge1.5-loss0.03-er40-seed101-n64-wloss0.1-tap0.25-reseed64-gain28-trim0.1-0.16.json)

Across five resident-mask amplifier settings on this matrix pair, the lowest two-stage field RMS was **14.47%** at 29.5 dB nominal gain, with **11.34–11.43 core fJ/MAC** and **−0.442 dB** minimum sampled gain. Setting nominal gain to the 30 dB amplifier cap gave **9.68–9.96 core fJ/MAC**, **16.86%** RMS and **−0.762 dB** minimum gain. The two-branch resident circuit has yet to meet the 10% precision and 0 dB gain criteria together. [Gain sensitivity and energy breakdown](../results/multiplier-3h/post-window-width/fourier64-two-branch-gain-sensitivity.json)

## Reproducing the layout and estimates

Run the following from the post-window-width results directory. The numerical runner uses NumPy and SciPy. The SVG renderer uses Python, and the PNG and four-page PDF export also use librsvg, GObject and Cairo.

~~~sh
python draw_fourier64.py
python draw_fourier64_register.py --pdf
OPENBLAS_NUM_THREADS=1 python fourier64_register.py --calls 256 --gain-db 26 --margins .19 .30 --edge-ps 1.5 --reseed 64
OPENBLAS_NUM_THREADS=1 python fourier64_register.py --calls 256 --seed 159 --tap .10 --reseed 0 --gain-db 26 --margins .21 .39 --edge-ps 1.5
python fourier64_layout_energy.py --panel --edge-fj 10 --trim-fj 20 --fixed-mw 2
python draw_fourier64_two_branch.py
OPENBLAS_NUM_THREADS=1 python fourier64_two_branch_footprint.py
OPENBLAS_NUM_THREADS=1 python fourier64_two_branch_performance.py --basis --out /tmp/fourier64-two-branch-basis.json
OPENBLAS_NUM_THREADS=1 python fourier64_two_branch_performance.py --gain-db 28 --out /tmp/fourier64-two-branch-loaded.json
OPENBLAS_NUM_THREADS=1 python fourier64_two_branch_performance.py --gain-db 28 --direct-masks --out /tmp/fourier64-two-branch-direct-masks.json
~~~

## Shared-weight Fourier multiplier with two spectral bands

This 64 × 64 design holds one matrix locally while independent 64-tooth input vectors stream through. Two SFG waveguides compute four partial sums, each spanning all 64 input and 64 output coordinates. One DFG waveguide adds the partial sums on the original 64-tooth output grid. A shared-weight run used 9.42 and 9.57 electrical core fJ/MAC in two successive stages programmed with different matrices. [64-wide result and complete component ledger](../results/multiplier-area-1h/semantic/compact-fourier/tight-003.json)

```mermaid
flowchart LR
    X["64-tooth input comb"] --> S["Coherent input splitter"]
    S --> A["SFG A · two pump bands · 16 visits"]
    S --> B["SFG B · two pump bands · 16 visits"]
    A -->|"Native data and idler return"| A
    B -->|"Native data and idler return"| B
    A --> WA["Filter and return pump A"]
    WA --> CA["Couple to coherent top-up A"]
    CA --> A
    B --> WB["Filter and return pump B"]
    WB --> CB["Couple to coherent top-up B"]
    CB --> B
    A --> RA["Select and phase-align the two A idler bands"]
    B --> RB["Select and phase-align the two B idler bands"]
    RA --> C["Coherently combine A and B in each band"]
    RB --> C
    C --> D["One DFG encounter with two read tones"]
    D --> T["Filter and replenish the two read tones"]
    T --> D
    D --> F["Select native band and amplify"]
    F --> Y["64-tooth output comb"]
```

**Programming the weights.** For each of the 127 diagonals indexed by the difference between output row and input column, collect the matrix entries by input column and zero-pad out-of-range positions. Fourier-expand each diagonal across those 64 column positions. One Fourier order then supplies a programmed convolution across all 64 coordinates. Summing all 64 orders reconstructs the dense matrix. The programmed pump phases and a 0.625 ps timing difference per lap supply the phases used in the reconstruction. The ideal complex-field transformation reproduced every basis input for a sampled dense complex matrix to a maximum entry error of about 2 × 10⁻¹⁴. [Diagonal compiler](../results/multiplier-3h/semantic/sfg/ordinary_diagonals.py) · [Packed mask sequence and basis test](../results/multiplier-area-1h/semantic/compact-fourier/simultaneous.py)

In algebraic terms, let $a_d(j)=W_{j+d,j}$ where $0\le j+d<64$, and zero elsewhere. Write $h_m(d)=\frac{1}{64}\sum_j a_d(j)e^{2\pi i m j/64}$. The contribution from Fourier order $m$ to output coordinate $r$ is then

$$
y_r^{(m)}=\sum_{j=0}^{63} h_m(r-j)e^{-2\pi i m j/64}x_j,
\qquad y_r=\sum_{m=0}^{63}y_r^{(m)}.
$$

Thus the 127 coefficients in $h_m$ specify one convolution for all 64 output rows. Two such coefficient sets share each SFG pump packet. The physical compiler folds carrier phases, register timing and nominal loss compensation into the pump coefficients. [Compiler implementation](../results/multiplier-3h/semantic/sfg/ordinary_diagonals.py)

**Optical schedule.** Each branch has a sequence of 16 distinct weight-comb packets. Each packet encodes two Fourier orders at once. On visit 1, A processes orders 1 and 17, while B processes 33 and 49. On visit 16 they process 16 and 32, and 48 and 0, respectively. Each packet occupies teeth 0–126 and 128–254 relative to its pump carrier, with 25 GHz spacing and a 6.35 THz span. Each signal/idler loop accumulates over 16 visits. At release, timed delays of 10, 20, 30 or 0 ps align the four contributions. The matching bands from A and B combine. Two read tones spaced by 3.2 THz then translate the two resulting idler bands onto the same output frequencies in one DFG traversal. Cross-conversion also generates unwanted sidebands. About 49% of the DFG-generated signal power lay outside the 64 selected teeth in the two-stage run. The reported error measures those selected teeth. [Optical propagation](../results/multiplier-area-1h/semantic/compact-fourier/simultaneous.py) · [Spectral and timing ledger](../results/multiplier-area-1h/semantic/compact-fourier/tight-003.json)

**Sharing the matrix.** After each SFG encounter, the surviving programmed pump light is separated and returned to the matching slot in its branch’s local 1.2 ns loop. A fixed coupler combines that field with a calibrated optical top-up. The simulated SFG return-coupler field coefficient is 0.72, and the assumed round-trip loss is 0.3 dB before that coupling. The DFG read tones use a third local return loop. The energy budget charges the initial fill and subsequent replenishment. Each matrix was held for 24 independent inputs in each of three separately simulated streams. A fresh vector can enter every 1.2 ns because several vectors overlap in the signal loops. The 5 ns between first and last SFG encounters is internal latency. The schedule gives about 0.833 Gvector/s and 128 useful real MACs per SFG guide transit, counting 4,096 useful MACs per vector over 32 SFG guide transits. [Coherent pump controller](../results/multiplier-3h/semantic/sfg/calibrated_return.py) · [Cold-fill and optical energy model](../results/multiplier-area-1h/semantic/compact-fourier/probe.py)

| Electrical core energy | Stage 1, fJ/MAC | Stage 2, fJ/MAC |
|---|---:|---:|
| SFG weight fills and top-ups | 3.17 | 3.19 |
| DFG read-tone fill and top-ups | 3.16 | 3.16 |
| Output signal amplifier | 3.09 | 3.23 |
| Total | 9.42 | 9.57 |

The estimate uses 4× the archived nonlinear conversion slope and excludes drive electronics, static bias and calibration. Nominal area is 70.32 mm² per stage, including 39.23 mm² of device sites, 14.86 mm² of passive delays and 16.23 mm² of routing clearance. Two-stage native-field RMS was 14.03% on the sampled dense matrices. The worst stage-1 projected gain was +0.064 dB and the worst stage-2 gain was −0.088 dB. The latter is about 1.0% low in field amplitude. The optical search retains this candidate for its energy and treats the measured gain shortfall and field error as separate quantities. [Original run](../results/multiplier-area-1h/semantic/compact-fourier/tight-003.json) · [Search comparison](../results/multiplier-area-1h/comparison.md)


A matched follow-up increased only the second stage’s output amplifier setting by 0.12 dB. Each pair of runs used the same matrices, input vectors and optical noise draws. All sampled gains in both stages were positive after the trim. The energy increase was 0.086 core fJ/MAC in the adjusted stage on each matrix pair. Two-stage error remained above the 10% design point. [Follow-up measurements](../results/multiplier-area-1h/semantic/compact-fourier/followup-gain-trim.json) · [Reproduction](../results/multiplier-area-1h/semantic/compact-fourier/followup_gain_trim.py)

| Dense matrix pair | Weakest projected gain, original → trimmed | Worst-stage core fJ/MAC, original → trimmed | Two-stage native field RMS, original → trimmed |
|---|---:|---:|---:|
| Original | −0.088 → +0.025 dB | 9.57 → 9.66 | 14.03% → 14.82% |
| Independent | −0.063 → +0.049 dB | 9.63 → 9.72 | 13.57% → 14.29% |

### Alternatives for returning the two spectral bands to the native grid

The SFG idlers are near 552 nm and the required output is near 1540 nm. Each of the two idler bands carries a 64-coordinate partial sum. For each coordinate the readout must translate two complex fields onto the same output tooth and add them with the programmed relative phase. The two DFG read tones near 860 nm differ by 3.20 THz. A single native 64-tooth grid spans 1.575 THz at 25 GHz pitch. A time-invariant splitter, filter or passive combiner can route the idlers and align their phases. Translation of their carrier requires a driven interaction. [Wavelength layout](#following-one-vector-and-its-weights) · [Two-band propagator](../results/multiplier-area-1h/semantic/compact-fourier/simultaneous.py)

In the 24-vector shared-weight test the DFG tones cost 3.159 electrical core fJ/MAC. At 4,096 useful MACs/vector and 833 million vectors/s, that is 12.94 pJ/vector or 10.78 mW of average electrical power. This provides a replacement budget at the same useful transfer, error, latency schedule and downstream amplifier loading. The SFG masks and native amplifier together consumed the other 6.50–6.56 fJ/MAC in the higher-cost stage on the two matrix pairs. The simulated cost excludes static bias, control and calibration. [Matched readout energy ledgers](../results/multiplier-area-1h/semantic/compact-fourier/readout-comparison.json)

| Matched loaded operating point, 24 vectors per matrix | DFG read pumps, core fJ/MAC | Higher-cost complete stage, core fJ/MAC | Two-stage native RMS |
|---|---:|---:|---:|
| Reference, 0.70 rad per read tone and 0.30 dB return | 3.16 | 9.66–9.72 | 14.29–14.82% |
| Lower drive, 0.65 rad and the same return | 2.72 | 9.53–9.60 | 14.29–14.82% |
| Hypothetical 0.10 dB whole-loop loss, 0.70 rad | 1.90 | 8.40–8.46 | 14.31–14.84% |
| Supply fresh read tones every vector, 0.70 rad | 29.91 | 36.40–36.46 | 14.25–14.79% |

These runs use the same two matrix pairs, native gain-margin rule, 4× conversion slope and nominal signal path. The SFG masks are recompiled when the DFG drive changes. The 0.65 rad setting saves about 0.44 fJ/MAC of read pump but needs about 0.3 fJ/MAC more SFG weight energy. The 0.10 dB return case assumes that lower loss can be achieved across the assembled pump loop. All four comparisons use native-mode projection at the output. [Matched simulations](../results/multiplier-area-1h/semantic/compact-fourier/readout-comparison.json)

**Read-tone lifetime.** The two read tones are independent of the matrix coefficients. In a separate matched 96-vector stream, the SFG masks were reloaded every 24 vectors in both cases, using a fixed matrix per stage. Letting the DFG tones circulate for all 96 reduced the read-pump energy from 3.159 to 2.287 fJ/MAC at the same 0.30 dB return loss. For the original matrix pair, the higher-cost stage fell from 9.706 to 8.837 fJ/MAC, and two-stage native error changed from 14.724% to 14.761%. For the second matrix pair, the stage fell from 9.663 to 8.794 fJ/MAC, and error changed from 14.378% to 14.412%. The lowest sampled gains after longer reuse were −0.010 and −0.178 dB, respectively. These small gain deficits also appeared when refilling every 24 vectors on the same longer input streams. [Matched 96-vector measurements](../results/multiplier-area-1h/semantic/compact-fourier/readout-lifetime.json)

**Read the two bands successively in the same guide.** On the first encounter one read tone converts the first idler into a native field. Hold that field, then send it through the same guide with the second idler and its matching tone. The second encounter adds to the existing native field. Temporal isolation keeps each idler away from the other lane’s read tone. Matching the original weak-field coefficients also matches the attenuation of the first contribution during its second encounter. With ideal storage, the read angles are 0.701 and 0.573 rad. With 0.4 dB on each of the two delayed paths (the first native field and the second idler), they become 0.760 and 0.603 rad.

| Successive DFG encounters, 24-vector workload | DFG read pumps, core fJ/MAC | Higher-cost stage, core fJ/MAC | Two-stage native RMS |
|---|---:|---:|---:|
| Ideal staging | 2.64 | 9.14–9.20 | 14.29–14.82% |
| 0.4 dB staging on each delayed field | 3.04 | 9.54–9.60 | 14.28–14.81% |

These simulations propagate the complete intermediate native field through the second DFG interaction, with depleted pumps and the same fixed gain-margin rule as the simultaneous tests. With ideal isolation, the unwanted translations disappear, while unconverted idler and pump light still exit at their own frequencies. At 0.4 dB staging loss the energy is effectively tied with the 0.65 rad simultaneous setting tested above. The two-encounter candidate still needs a routed delay, optical switching and verified timing and extinction. Extra driver energy, area and sustainable vector rate are open. [Sequential readout implementation](../results/multiplier-area-1h/semantic/compact-fourier/readout_serial.py) · [Matched measurements](../results/multiplier-area-1h/semantic/compact-fourier/readout-serial.json)

**Frequency-selective DFG.** The present broadband mixer also lets each idler mix with the other lane’s tone. About 49% of the generated DFG signal power lands outside the selected native grid on the original matrix pair. A candidate converter would phase-match both intended pathways across all 64 coordinates and suppress both unwanted pathways before they consume conversion strength. For an ideal lossless three-mode interaction, each native tooth couples to the normalized sum of its two idlers with per-idler field transfer $t\sin(\sqrt{2}\,\theta)/\sqrt{2}$, where $t=10^{-0.3/20}$ is the common output-interface transmission. The current two-tone model gives 0.52355 per idler at $\theta=0.70$. A perfectly selective converter matches this at 0.61749 rad. Read energy proportional to $2\theta^2$ falls from 3.16 to about **2.46 fJ/MAC** under the same fill, coupling and loss assumptions. An extra 0.75 dB of output insertion would consume essentially all that pump advantage at matched field transfer. This is a weak-field design target. It requires broadband selective coupling, loaded propagation and an area budget for the physical device. Mode-selective nonlinear conversion has been demonstrated with shaped 33-line, 25 GHz combs in PPLN. Simultaneous conversion of all 64 coordinate pairs requires a different transfer function. [Baseline transfer coefficients](../results/multiplier-area-1h/semantic/compact-fourier/tight-003.json) · [Experimental mode-selective conversion](https://www.nature.com/articles/s41598-017-06564-7)

**Four-wave mixing.** Bragg-scattering FWM can translate a complex signal by the frequency difference between two pumps. Li, Davanço and Srinivasan demonstrated over 60% photon-flux conversion between 980 and 1550 nm, with less than 60 mW of continuous-wave optical pump power and a reported signal conversion bandwidth above 1 GHz. A replacement for this multiplier needs two matched translations from the 552 nm region to the 1540 nm grid, all 64 complex field coordinates in a 40 ps packet, and a net electrical saving after pumps, filters, stabilization and output gain. The experiment establishes the mechanism. Its wavelength pair and mode coverage do not establish the multiplier energy. [Experimental FWM converter](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=919498)

### Direct native-band DFG in the two compute branches

Changing the weight carrier changes where the matrix product is generated. Set the data frequencies to $f_j=f_0+j\Delta f$ in the 1540 nm region. Supply a weight comb near 770 nm with frequencies $2f_0+q\Delta f$. Weight tooth $q=j+k$ mixed with input tooth $j$ produces an idler directly at $f_k$. Separate the generated field from the surviving input using two polarizations or spatial modes, rotate or route the idler into the original port mode, and combine the two branches coherently. This removes the terminal frequency converter and its fixed read-tone loop. A waveguide experiment generated orthogonally polarized photon pairs at 1540.4 nm using a 770.2 nm pump. The reported spectrum was 2.4 nm FWHM. The proposed 64-tooth port spans about 12.5 nm, and efficient stimulated coupling for every intended pump–data pair still needs characterization. Ordinary SFG of two optical inputs would instead produce their higher sum frequency. [Degenerate waveguide experiment](https://www.cpsjournals.cn/en/article/doi/10.1088/1674-1056/acd8b3) · [Seeded type-II DFG experiment](https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=920231)

In weak conversion a single visit gives $b_k\propto\sum_j p_{k+j}x_j^*$, a conjugating Hankel map. For the project's signed-real encoding $x_j^*=x_j$. To program an arbitrary dense $W$, put $A_{qj}=W_{q-j,j}$ where the row is in bounds and zero elsewhere. Inverse Fourier-transform each row of $A$ across $j$. On visit $m$, apply the resulting pump mask $p_m(q)$ while the data carries the phase ramp $\exp(2\pi i m j/N)$. The DFG conjugates that ramp. Summing the native idlers for all $N$ orders gives $Wx$ for real inputs and $Wx^*$ for general complex inputs. A time-domain ideal-field check verified every entry of four signed-real 64 × 64 matrices to within $6\times10^{-15}$, and directly checked both two-stage products. The calculation assumes flat phase matching, periodically extended packets and normalized gain. [Compiler and field test](../results/multiplier-area-1h/semantic/compact-fourier/direct_native_dfg.py) · [Results](../results/multiplier-area-1h/semantic/compact-fourier/direct_native_dfg.json)

The simplest two-guide layout uses one native idler band per guide, 32 visits per branch and 127 pump frequencies per visit, spanning 3.15 THz at 25 GHz pitch. The previous 16-visit design encoded two Fourier orders in pump bands separated by 3.2 THz and used the terminal DFG to fold both idler bands onto one output grid. With direct DFG that second pump band also displaces its idler by 3.2 THz. Retaining 16 visits would take independent modal lanes, additional parallel guides or another verified encoding. With the original 40 ps packet, 12 ps gate settling, 0.625 ps slip per visit and one clearing slot, the one-lane 32-visit schedule needs at least 2.355 ns per new vector. Additional guides, faster switching, longer storage and guard generation all change the area or energy comparison.

At 24-vector reuse the reference two-band multiplier spends 3.16 core fJ/MAC on its terminal read tones. Holding output amplifier energy fixed would leave about 6.35–6.39 fJ/MAC for the direct design's weight pumps and other replacement hardware to match the original 9.66–9.72 fJ/MAC totals. At 96-vector read-tone reuse the reference spends only 2.29 fJ/MAC on those tones. A matched total for the compact direct design requires its own coupling per pump joule, depleted pump recovery at 770 nm, routing losses, parametric noise and loaded two-stage precision at the same rate. The earlier 9.25 fJ/MAC direct-DFG estimate uses one selective guide per row at width 128. [Reference energy](../results/multiplier-area-1h/semantic/compact-fourier/readout-comparison.json) · [Longer read reuse](../results/multiplier-area-1h/semantic/compact-fourier/readout-lifetime.json) · [Prior row-parallel direct DFG](coherent.md)

The follow-up optimization compared two- and four-branch native DFG, two-mode shared guides, pump reuse, finite optical handoff and visible-band storage area. [Direct-DFG search and operating limits](../results/native-dfg-15min/comparison.md)

[Four-guide direct DFG drawings, dimensioned floorplans and area optimization](fourier64-direct-dfg/README.md)
