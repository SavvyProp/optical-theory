# Spatial routing for a 64 × 64 optical MVM

The strongest layout simplification is to let eight nonlinear sites generate coherent partial fields on overlapping frequencies. A fixed delay on each site supplies a known spectral phase. A broadband eight-input combiner returns one native, 64-tooth field. The full weight compiler suppresses unwanted frequencies at that common port. With a 25 GHz grid, a 200 ps circulation period and the archive's standard 4 mm exchange switches, the packed site estimate is **74.93 mm²** with separate signal and idler delay sites, or **58.86 mm²** if sets of eight rails can share tightly packed spirals. The 16 pump fiber interfaces, exclusive access routing and electronics are additional. A shorter 1.9 mm switch and bundled rails can bring the site estimate below 50 mm². These figures depend on optical access, switching and phase control that still need a physical design. [Packed area and separate component allowances](delay-star-area.csv)

## Two ways to implement the larger matrix

**Independent local 8 × 8 tiles.** A fine input router sends tooth `n` to rail `n mod 8`. A second router selects the output by `o mod 9`. Within each input/output pair, every `q = o+n` is distinct because 8 and 9 have least common multiple 72. The pump programs up to 64 independent coefficients in one guide visit. A spurious first-order idler differs from a wanted output by a nonzero multiple of 8 smaller than 72, so it leaves by a different terminal router port. Eight data groups stay at the eight guides while nine idler registers, including one bypass station, circulate. The dense native comb needs nine visits and 72 useful tile calls. One output group has eight teeth and eight groups have seven. A second chart uses bins 0–70 except those equal to 8 modulo 9, giving eight full 8 × 8 tile groups and eight visits. That chart requires the same punctured format at both ends. Both constructions cover arbitrary dense and singular real matrices at first order. The system study tests what broadband idlers do when they return to a driven guide. [Carrier-by-carrier verification](crt-audit.json) · [Router and time-domain code](crt_fabric.py)

**Cooperative delay and combiner.** In guide `i`, source group `p` has eight carriers `n_j = p+8j`. For every global pump coordinate `q=0,…,126`, define `o_j=q−n_j` and set the desired value to `W[o_j,n_j]` in the native band and zero outside it. Give branch `i` delay `δ_i=iT/64` and combine the eight fields in a balanced tree. Its transfer at output index `o` is

$$
H_i(o)=8^{-1/2}\exp(-2\pi\mathrm{i}\,o\delta_i/T).
$$

At fixed `q,p`, the eight-by-eight array `H_i(o_j)` is unitary because the `o_j` differ by eight bins. Multiplying the eight desired values by its conjugate transpose solves for the eight site pumps. The aggregate squared pump coefficient norm equals the squared Frobenius norm of the requested matrix. The normalization already includes the passive tree's field coefficient of `1/√8`. Fabricated coupler excess loss, propagation, source delivery, back-conversion and gain still enter the energy budget. Every branch can illuminate the full native output band and exterior modes before the final coherent sum. The local branch implements a programmed Hankel map. Its physical work differs from solving 64 isolated 8 × 8 blocks. [Delay-star basis audit](delay_star.py) · [All-address coarse-router control](coarse-global-addresses.csv)

The full address extension matters. A separate test using an intentionally mixing eight-tap, 200 GHz-pitch coarse router and only the local 64-line mask fit all native coefficients of a dense Gaussian matrix but left **33.7% exterior field RMS** relative to the target. Extending to 127 global lines canceled those exterior coefficients to numerical precision at unit normalized pump energy. The 127 lines occupy 3.15 THz at 25 GHz. They carry linear combinations of matrix entries. Simultaneous multi-tone conversion and receiving-port extinction still need measurement. [All-frequency compiler and adverse-device tests](coarse_global.py)

Use a common midband phase-matching center as the initial design for the cooperative star. Identical guides give a diagonal per-interaction conversion factor multiplying each row of the unitary frequency system. A compiler can divide a wanted coefficient by its measured transfer when the transfer is sufficiently large. Different per-site QPM centers require solving the full measured system, including responses to exterior idlers. Each guide contributes to many output bands. The phase-matching bandwidth cannot be inferred by assigning one nominal eight-tooth output group to each site.

```mermaid
flowchart LR
    X["64 teeth, one spatial input"] --> G["Two-copy optical guard"]
    G --> F["Fine input sorter"]
    F --> S["Load eight signal rails"]
    S --> NL["Eight PPLN guides"]
    P["Eight external optical pump returns"] --> NL
    NL --> R["Separate native signal and idler modes"]
    R -->|"Surviving signal to next site with calibrated delay"| S
    R --> I["Eight stationary idler registers"]
    I -->|"Held partial field on next visit"| NL
    I -->|"Release in a common packet window"| C["Balanced broadband combiner"]
    C --> A["Native output gain and shutter"]
    A --> Y["64 teeth, one spatial output"]
```

## Preserving a complete native waveform

A single 40 ps rectangular native packet on a 25 GHz grid has only one comb period. Even an ideal, lossless eight-arm DFT router sends **32.81%** of an isolated tone's energy to the other outputs during such a burst. The exact fraction for `m=T_packet Δf≥1` is `(1−1/8²)/(3m)`. An ideal periodic brick-wall interleaver passes 77.63% of that one-period tone's energy into the correct rail. Center-frequency measurements alone miss the burst edges. [FIR and ideal brick-wall screening](finite-packet.csv)

For the two-router tile design, a 50:50 splitter, 40 ps differential delay and timed merger produce two consecutive copies of the input, each at field amplitude `1/√2`. The eight-arm filter spans 35 ps, leaving a full period of correctly sorted field. At output, a timed switch sends the first 40 ps to a 40 ps delay and its later tail to the short arm. A passive combiner overlaps them at `1/√2`. A nine-arm terminal FIR spans 35.56 ps. Numerical synthesis with arbitrary broad raw idler spectra recovered the complete complex time waveform below `2×10⁻¹⁴` RMS in this ideal case. Charge **3.01 dB each** for input duplication and output folding. A passive fixed splitter and combiner at a wrapper costs 6.02 dB there, and needs a shutter if other temporal copies survive. Measured electrical edges and pulse spill are additional. [Full FIR replay](crt-audit.json) · [Finite switch transitions](switch-edges.csv)

The cooperative design admits two implementations of the short differential delays.

- **Delay the output rails.** Static delays span 0–4.375 ps. The same two-window extraction recovers a complete packet. At a 4 mm gate length, the shared output fold occupies 2.43 mm² for one gate, one fixed combiner and the 40 ps delayed arm. Making the second, relative combining ratio time dependent gives a two-gate allowance of 3.34 mm². A design that skips the fold has native-window edge and out-of-window spill to test.
- **Carry the delay on the input rails.** Set the signal hop from site `i−1` to `i` to `τ+δ_i−δ_(i−1)`, including the wrap. Set the launch delay for source group `p` to `δ_p`. The cumulative relative data delay at site `i` is then `δ_i` on every visit. Apply pump phase `exp(−2π i q δ_i/T)`. Conjugation of the delayed input in DFG supplies the compensating `n` phase and gives exactly the desired `o=q−n` phase. The idler and pump use a common 40 ps window at every site. A static output tree can sum all eight optical fields directly. The two input copies give a correctly sorted interval [35,80] ps. Capturing the 44.375 ps interval [35.3125,79.6875] ps leaves **0.3125 ps margin at each end**. Extra signal energy in the working guard is 10.94% at fixed native tooth power. Core loading should transport any regenerated signal with these same physical delays. [Finite impulse, nonlinear-product and timing audit](moving-delay-waveform.csv)

For one held-out panel of three white inputs and a dense Gaussian matrix, equal 1.5, 4, 8 and 33 ps input splice and capture edges gave 1.6%, 4.5%, 7.8% and 23.3% RMS in the moving-signal model. An aligned rank-one matrix with an all-ones input gave 20.5%, 24.9%, 28.7% and 40.2%. The large difference comes from the temporal peak at the switch seam. A separate independent per-hop timing error of 5 or 25 fs gave 2.7% or 13.1% RMS in the white panel, even with optical center phase rephased. These are linearized whole-field tests before the optical amplifier. A wider load window may ease the capture edge if neighboring live slots tolerate the extra signal tails. [Time-domain calculation](delay_star.py)

## Area and sustained issue

| Design at 200 ps lap | Physical guides | Exchange switches, signal + idler | Separate-rail sites | Bundled-rail sites |
|---|---:|---:|---:|---:|
| Nine-visit dense CRT, two wrappers | 8 | 8 + 9 | 85.23 mm² | 67.63 mm² |
| Eight-visit punctured CRT, two wrappers | 8 | 8 + 8 | 81.28 mm² | 64.84 mm² |
| Cooperative coarse router, two wrappers | 8 | 8 + 8 | 77.6 mm² | 61.2 mm² |
| Cooperative delay star, fixed output fold | 8 | 8 + 8 | 77.36 mm² | 60.92 mm² |
| Cooperative delay star, phase carried on signal | 8 | 8 + 8 | 74.93 mm² | 58.86 mm² |

These rows use 4 mm × 0.25 mm exchange cells, eight 5 mm × 0.25 mm PPLN devices and four mode/dichroic routers per guide. They include native restoration, taps, shared gate sites, phase trims and on-chip signal/idler paths with `n_g=2.2`. The eight-rail common spirals require 15 µm pitch and 250 µm bend radius with feasible access from separated sites. Independent spirals price a second physical placement assumption. The 120 ps estimates credit short connecting corridors and require a detailed port-and-bend fit. No placement-and-routing verification has been performed on this new bank. The archive's site model excludes eight off-chip weight returns while retaining 16 pump interfaces. [Reference component geometry](../../native-dfg-layout/placement/plan.py) · [CRT site inventory](crt-area.csv) · [Cooperative site inventory](delay-star-area.csv)

| Moving-signal star, 1.9 mm gates | 120 ps lap | 150 ps lap | 160 ps lap | 200 ps lap |
|---|---:|---:|---:|---:|
| Bundled rails | 46.28 mm² | 47.75 mm² | 48.23 mm² | 50.15 mm² |
| Separate rails | 62.28 mm² | 63.77 mm² | 64.26 mm² | 66.23 mm² |

The signal delay changes by +0.625 ps on seven hops and −4.375 ps on the wrap. A parallel spiral bundle must use the shortest segment, then add seven 0.681 mm equalization leads. The resulting increment is about 0.37 mm² and is included above. Separate spirals can absorb those differences in their winding lengths.

An assumed 127 µm fiber pitch and a 0.2–0.4 mm landing depth add **0.41–0.81 mm²** for 16 ports, before exclusive routing, fiber attach keepouts and RF packaging. One fabricated 775 nm edge coupler measured 3 dB/facet using three taper sections with nominal lengths 200, 100 and 100 µm. A second chip measured approximately 3.48 dB/facet and used an 80 µm taper at 127 µm fiber-array pitch. These give return-loss stress cases of 6.0 and 6.96 dB before other losses. The 200 ps compact design already reaches 50.15 mm² before the landing allowance. The 160 ps compact design retains about 0.96–1.36 mm² after it. [Liu et al., edge-coupled nonlinear waveguide](https://www.researching.cn/ArticlePdf/m00105/2022/1/1/016001.pdf) · [Near-visible grating-coupler measurement](https://iris.cnr.it/retrieve/60689b9d-45cd-4660-91f8-275075a3bea8/oe-29-13-20205.pdf)

As a gate-length sensitivity, fitting the 11 mm electrode length from the packaged 2.2 V switch into the same nominal 0.25 mm width gives **87.88 mm² bundled or 103.89 mm² separate** at a 200 ps lap, before interfaces. This recalculates the available delay-line lengths when the gate becomes longer. The measured switch package and RF pads would need independent area. [Gate-length sweep](delay-star-area.csv) · [Packaged electro-optic switch](https://pmc.ncbi.nlm.nih.gov/articles/PMC13637627/)

Uniform starts every `(visits+clears)×slot` are feasible in the integer-slot model when that phase count and the number of interleaved streams are coprime. The lap equals the slot times the stream count. At 64 × 64 there are 4,096 useful real MACs and 8,192 operations per vector.

| Design | Streams, lap | Visits + clear | New vector every | Independent-vector rate | Useful arithmetic rate |
|---|---|---|---:|---:|---:|
| Moving-signal star | 1, 120 ps | 8 + 2 | 1.20 ns | 0.833 Gvec/s | 6.83 TOPS |
| Moving-signal star | 2, 160 ps | 8 + 1 | 0.72 ns | 1.389 Gvec/s | 11.38 TOPS |
| Moving-signal star | 2, 200 ps | 8 + 1 | 0.90 ns | 1.111 Gvec/s | 9.10 TOPS |
| Dense CRT | 2, 200 ps | 9 + 2 | 1.10 ns | 0.909 Gvec/s | 7.45 TOPS |

At the 160 ps two-stream operating point, the 44.375 ps data packet leaves 35.625 ps between working windows. A measured 33 ps 10–90% switch transition fits that interval on timing alone. This leaves little optical settling margin and says nothing about mask rise times or the subperiod splice inside the input wrapper. Dark-state extinction and two-stage replay decide whether the clearing count is sufficient. [Slot conflict and edge budgets](qualified-clocks.csv)

## Loss, precision and power boundaries

- Zhuang and colleagues fabricated the relevant pole-free optical FIR topology with eight uniform taps, a slab, 20 GHz channel spacing and 3.4 × 0.9 mm² area. They measured approximately **12 dB on-chip insertion** relative to a reference and −18 dB adjacent crosstalk. A conventional 16-channel 25 GHz SiN AWG measured 2.7 dB and −13 dB in 6.8 × 0.7 mm². The same paper's eight-channel 200 GHz device measured 1.5 dB and −24 dB. Those lower losses motivate conditional targets. Their complex impulse response and phase across all occupied coarse channels would need measurement before substituting them for the custom uniform-tap circuit. A separate 100 GHz 8 × 8 router measured about 1.2 dB with adjacent/nonadjacent crosstalk below −19.1/−15.5 dB. [Zhuang et al., equal-tap FIR](https://www.ecse.monash.edu.au/staff/lowery/AJL%20Papers%20PDFs/Zhuang%20OFDM_AWGR%20OFC-2015-W3C-2.pdf) · [SiN channel-spacing series](https://ieeexplore.ieee.org/abstract/document/8030983) · [Fan et al., 8 × 8 router](https://opg.optica.org/jlt/abstract.cfm?uri=jlt-43-11-5366)
- Seven reciprocal splitters form the broadband star. A TFLN MMI measured roughly 0.4 dB excess at 1550 nm and under 1.5 dB across the measured span. Applying the central figure at all three levels gives **1.2 dB excess per branch** in addition to the normalized field redistribution. The integrated tree's broadband imbalance, phase and loss remain to be measured. [Sun et al., measured MMI loss](https://olab.physics.sjtu.edu.cn/papers/2022/18.%20Xuerui%20Sun_COL_2022.pdf)
- Native coupling between a SiN routing layer and an LN active layer depends strongly on the interface. A bonded platform measured under 0.1 dB per adiabatic mode transition at telecom wavelengths. Abrupt transitions on separate transfer-printed coupons measured 1.8 ± 0.2 dB per facet near 1550 nm. Bringing both polarizations through a working poled section, exchange cell and routing layer needs a matched transfer measurement. [Bonded adiabatic interface](https://www.nature.com/articles/s41467-023-39047-7) · [Transfer-printed interface](https://doi.org/10.1364/OME.551748)
- At native signal and idler frequencies, polarization leakage can compete with a weak preamplifier idler. A 0.4 mm TFLN splitter/rotator measured below 0.64 dB insertion and more than 20 dB extinction. A carrier-resolved first-Born cold-leakage replay of the cooperative 200 GHz coarse-router control used one passive mode rotation per site. At −25 dB raw target gain and 0.15 dB return loss, 20/30/40 dB isolation gave 1.43/0.50/0.16 times the wanted signal in parasitic cold field for one seed. Full recalibration cost 3.40/1.27/1.03 times the perfect-isolation pump energy. With a subsequent 0.02 rad phase and 2% amplitude drift, native matrix RMS was 4.1/1.4/0.4%. Saturation and higher-order DFG remain outside this test. [Measured TFLN polarization splitter/rotator](https://opg.optica.org/ol/abstract.cfm?uri=ol-50-3-710) · [Mode leakage sweep](mode-bleed.csv)
- A measured low-loss MZI achieved 0.15 dB optical insertion and 34 dB extinction with 120–160 ps switching. A packaged 2 × 8 TFLN switch achieved 33–34 ps transitions. Its 1.1 cm electrical sections used 50 Ω terminations and 2.2 V low-frequency half-wave voltage. Time and power data from those different geometries cannot all be assigned to a 1.9 mm gate. [Low-loss MZI measurement](https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.5.033206) · [Packaged switch, voltage and termination](https://pmc.ncbi.nlm.nih.gov/articles/PMC13637627/)

The moving-signal design requires about 18 gate pulses per vector under a one-pulse-per-exchange model, spanning eight data exchanges, eight idler exchanges, one input splicer and one output shutter. At delivered amplitude `V` and equivalent rectangular duration `d`, `18 V² d/R` prices independently terminated loads. For 40 ps and 50 Ω this is **0.88, 3.52 or 17.0 fJ/MAC** at 0.5, 1.0 or 2.2 V. A 6 fJ/MAC optical core leaves 0.91 pJ/pulse to reach 10 fJ/MAC, corresponding to 1.07 V at the load before other peripherals. At 1 Gvec/s each unpriced 4.096 mW adds another 1 fJ/MAC. Shared RF distribution, resonant energy recovery or lumped gating change that budget through their actual load, electrical losses and optical timing. The termination scenario excludes driver supply losses, DC bias, thermal stabilization and packaging. [Driver sensitivity and available static-power margins](control-load.csv)

## Scaling and alternative fabrics

For `N=M×P`, choose `M` star branches and `P` input residue groups. The `M` input teeth per residue are spaced by `P`, so fixed site delays `iT/N` again give an `M×M` unitary alias matrix. With factors near `√N`, guide sets, both signal and idler rails, gain/clear sites, fiber endpoints and fixed binary-tree components each scale as **O(√N)**. A fixed eight-tooth tile replicated across an arbitrarily growing dimension would instead need O(N/8) spatial groups; a folded time schedule or changing tile width is required. The cooperative global compiler needs up to **2N−1 simultaneously addressable pump frequencies per mask** and O(N²) independent matrix data in externally supplied programs. Broadcast lines and usable phase-matching bandwidth constrain growth well before a part-count asymptote.

An arbitrary dimension can reserve an internal `M×P≥N` carrier chart with near-square factors, assigning zero to unused inputs and requested outputs. Only the first N carriers need appear at the external port. With a fixed usable pump bandwidth, increasing N eventually requires smaller tooth spacing and a longer orthogonal packet. Optical path length, area and issue period therefore have separate scaling from part counts.

| N | Example grid | Global pump lines | Global span | Native span |
|---:|---:|---:|---:|---:|
| 64 | 50 GHz | 127 | 6.30 THz | 3.15 THz |
| 128 | 25 GHz | 255 | 6.35 THz | 3.175 THz |
| 256 | 12.5 GHz | 511 | 6.375 THz | 3.1875 THz |

A partial input sorter can use `g=1,2,4,8` active residues at N=64. Split each sorted group into `8/g` copies and add physical delays `lT/8`. Its transfer `F_(r,l)[n] = 1_(n mod g = r) exp(−2πi n l/8)/√(8/g)` combines with the delayed star to produce g exact unitary Fourier systems per pump frequency. The input packet on each rail contains 64, 32, 16 or 8 native teeth respectively. The one-residue limit is the archived Fourier-phase/Hankel principle in a spatial implementation. The eight-residue case exploits the small sorted input tile. For every g, input FIR support, copy delays and site skew sum to `(N−1)T/N`. Explicit dense real matrices from N=32 to 256 closed with maximum basis and exterior error below 4×10⁻¹⁴ in the linear model. A binary interferometer implementation would traverse `3+log₂(g)` couplers at N=64, giving a conditional 1.2–2.4 dB centered excess using the measured per-coupler proxy. At 160 ps, 1.9 mm gates and bundled rails, the resulting whole-stage sites for g=1/2/4/8 are 44.89/45.04/45.33/45.91 mm² before interfaces. This pricing assumes seven binary branch points, g−1 additional recombiners and g−1 phase trims. Its exact multiport transfer, temperature stability and actual layout need characterization. [Basis and norm tests](hybrid-basis.csv) · [Grid, guard and tooth budgets](hybrid-spectral-size.csv) · [Partial-sorter layout sensitivities](partial-sorter-area.csv)

The search also priced eight stationary idler group filters; one shared native idler bus with two coarse AWGs per lap; rectangular coprime spatial banks; and one, two or four guides with an eight-slot signal train and fixed coprime local idler rings. At 100 ps slots and 4 mm gates, those time-folded cases reached 1.14/2.05/3.41 TOPS using 56.6/62.8/71.5 mm² in the optimistic bundle case. Temporal serializers, inverse output selectors and cross-guide alignment accounted for much of the area saved by fewer nonlinear devices. [Time-fold coverage and complete site budget](time-fold.csv) · [Rectangular spatial alternatives](layout-frontier.csv)

The Python scripts use NumPy and SciPy. To reproduce the delayed-star carrier, waveform, area and control panels from the repository root, run these commands with the same scientific Python environment used for the system models.

```bash
OPENBLAS_NUM_THREADS=1 python results/monarch-8x8-1h/fabric/delay_star.py
OPENBLAS_NUM_THREADS=1 python results/monarch-8x8-1h/fabric/hybrid_input.py
OPENBLAS_NUM_THREADS=1 python results/monarch-8x8-1h/fabric/qualification.py
```

The nonlinear, vacuum, amplifier and independent-column pump-reuse experiments are in the campaign's system directory. [System models and trials](../system/)
