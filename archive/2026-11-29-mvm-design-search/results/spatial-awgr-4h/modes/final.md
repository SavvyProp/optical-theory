# Spatial WDM Fourier–Hankel rings

Campaign date 28 November 2026 UTC. The full four-hour window runs from 06:09:03 through 10:09:03. The last numerical export is 10:09:11 UTC.

The parallel-quadrature design represents a real 256 × 256 matrix on two simultaneous 64-tooth native waveguides. It uses 16 programmable DFG guides, two fixed-tone conjugators and two output amplifiers. Every native input and output uses the same spatial order, carrier grid, quadrature convention and nominal pulse. Each programmable guide traversal performs 128 useful real MACs. The eight-guide 128 × 128 control uses one real coordinate per native carrier and performs 64 useful real MACs per programmable traversal. Both use optical phase-order sums of Hankel actions and native spatial exchange. Their largest physical switching primitive is 2 × 2.

## Frozen operating points

Every completed resident-W row below comes from a distinct pair of dense, row-normalized real matrices, one per stage, and at least 96 independent vectors. One TOPS denotes 10¹² scalar operations per second. One real MAC counts as two operations. In-slot RMS includes all sampled field content during the useful native tooth period.

| Native matrix | W/device draws | Estimated cell / floor (mm²) | Real TOPS | Protected pump, SOA work + gates (fJ/MAC) | Full ideal carrier variant (fJ/MAC) | First / second in-slot RMS (%) | Lowest first / second local gain (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 × 128 | 2 | 45.19 / 29.08 | 6.69 | 6.13 | 25.42 | 9.93 / 14.00 | +0.067 / -0.044 |
| 256 × 256 I/Q | 2 | 94.09 / 59.40 | 27.74 | 4.03 | 8.57 | 11.14 / 15.16 | +0.045 / -0.182 |
| 160 × 160 | 1 | 45.00 / 28.97 | 8.82 | 5.54 | 17.48 | 11.81 / 16.73 | +0.076 / -0.062 |

The protected column charges 25% wall-to-optical high-pump generation, incremental SOA emission and modeled ASE at 12.1%, and every 1 V, 50 Ω gate pulse. The ideal full-carrier column replaces that SOA contribution with complete reservoir replenishment from the fitted saturation energy and lifetime. Actual transparency current, carrier efficiency, drivers, cooling, phase locks and comb-program electronics can increase power. The 10 fJ/MAC target is an energy reference.

The base IQ256 issues 0.21164 Gvector/s, drives 28 physical gate pulses per completed vector, and uses two 23.18 dB capped-and-trimmed SOAs. With 100 ps current pulses the conditional ideal supply needs approximately 1.65 W peak per SOA and approximately 8.78 fJ/MAC end to end. Real hardware has approximately 43 mW of allowable total average electricity per SOA to reach 10 fJ/MAC under the source and gate assumptions. The native read capture in this anchor is rectangular, the guard splice uses 1.5 ps, and the terminal filter has finite bandwidth. The complete layout, pulse widths, fanout, native drive traffic, and other operating regimes are available in the numerical records. [Frozen reference](curated-shortlist.json) · [Physical clock and layout](frozen-layout-ledgers.json) · [External waveform traffic](external-program-traffic.json).

## Changing W and preserving the whole optical packet

| IQ256 case | Input vectors | Independent W per stage | Core and gates (fJ/MAC) | Full ideal carrier (fJ/MAC) | In-slot RMS (%) | Three-period RMS (%) | Min local gain (dB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| full discovery residence · real256-60k-or90k-full-seeda | 96 | 1 | 4.03 | 8.57 | 11.1 / 15.1 | — / — | 0.060 / -0.068 |
| independent fixed candidate · locked-iq256-seedb | 96 | 1 | 4.03 | 8.57 | 10.9 / 15.2 | — / — | 0.045 / -0.182 |
| fresh independent W · locked-iq256-fresh-reusable-fit | 96 | 96 | 9.47 | 14.01 | 10.4 / 14.5 | 13.8 / 17.1 | -0.019 / -0.092 |
| resident W, fixed reusable fit · locked-iq256-resident-reusable-fit | 96 | 1 | 4.02 | 8.56 | 10.7 / 15.1 | 14.0 / 17.7 | -0.065 / -0.123 |

The IQ256 pulsed-carrier model requires at least 77.1% electrical-to-active-carrier efficiency for instantaneous replenishment, or 80.5% with 100 ps replenishment pulses. These limits spend the entire remaining electrical budget on terminal carrier replenishment. [Exact fitted reservoir](curated-shortlist.json).

The fixed reusable source correction is learned from an independent calibration matrix at each stage. It needs the listed numerical calibration probes once per device and no fit probes for each newly supplied W. The ordinary resident operating point can use a per-W simulated fit; its external programming burden is explicitly recorded. The direct fresh run loads 96 independent matrices at each of the two consecutive stages. The 3T metric includes emitted field over one period before and after the native T slot, with zero ideal field in both outside intervals. It is available on the later runs.

## Source-sensitive and shared-column controls

| Case | Native width | Independent columns per issue | Estimated mm² | Core and gates (fJ/MAC) | In-slot first / second RMS (%) |
|---|---:|---:|---:|---:|---:|
| EIM-N256-access0.1-delivery0.5-86 | 256 | 1 | 67.37 | 40.77 | 29.0 / 43.6 |
| source-bank-N256-projection-25-L1-gain23-mux0.1-seed970813 | 256 | 1 | 89.57 | 16.26 | 80.5 / 94.7 |
| source-bank-N256-projection-25-L1-gain28-mux0.1-cut0.17-tap1-seed970813 | 256 | 1 | 89.57 | 11.65 | 15.9 / 21.9 |
| source-bank-N256-projection-25-L0.85-gain29-mux0.1-cut0.15-tap1-seed970813 | 256 | 1 | 88.43 | 8.46 | 15.5 / 22.3 |
| dual-column-N128-True-B60000-G0-g2.8-eta1-s914303 | 128 | 2 | 51.51 | 22.75 | 20.2 / 33.4 |
| dual-column-N128-True-B60000-G12-g1.65-eta1-lap1.08-R96-s914303 | 128 | 2 | 53.01 | 10.87 | 11.9 / 18.3 |
| dual-column-N128-True-B60000-G0-g3.15-eta3-lap0.55-R4096-s914303 | 128 | 2 | 51.52 | 21.93 | 61.2 / 82.7 |

Conventional source-specific banks model a finite intermodal PPLN ridge, the coupled signal and idler aperture, modal access, distributed high-band loss and an independent single-tone front. The shared-idler candidate puts two high pumps and two low signals into a common output mode with actual five-wave depletion. Short source-specific pilots extrapolate cold-fill cost across the stated residence. The favorable flat 0.032-per-pJ computational-bank chart used by the frozen cases remains an unverified material projection. [Material chart](material-dual-bank-loaded.jsonl) · [Five-wave chart](material-duplex-loaded.jsonl) · [Single-guide transfer calibration](source-guide-aperture-replay-check.json).

A different topology uses one bank to compute two independent columns of the same real W. Its count is two real N × N MVMs per issue. It keeps the complex native field x+i y and restores conjugation with a single-tone DFG before or after the bank. A terminal conjugator can also generate output gain. Its tested high-power, short-pulse and high-return-efficiency operating points are tracked separately. [Basis and source architecture](quadrature.md) · [Two-column loaded data](paired-vector-loaded.jsonl).

## Native size and optical power constraints

- 50 mm², all complete frozen draws below 10% / 15% and gain ≥ -0.10 dB gives 128 × 128.
- 50 mm², all complete frozen draws below 12% / 18% and gain ≥ -0.25 dB gives 160 × 160.
- 100 mm², all complete frozen draws below 10% / 15% and gain ≥ -0.10 dB gives 128 × 128.
- 100 mm², all complete frozen draws below 12% / 18% and gain ≥ -0.25 dB gives 256 × 256.

The 50 and 100 mm² values are reporting objectives. The site floor combines occupied device, waveguide and facet strips. The larger optical-cell model includes feasible flight, return spirals, finite bend radius, controls and access geometry, while the external fiber buffers are excluded. A PDK floorplan, routing and packaged thermal design have not been validated. Row-normalized random-W errors do not bound aligned, nearly dark, or arbitrary operator-norm cases. An aligned rank-one IQ256 can request approximately 507 pJ on this native port and would lose about 5.7 dB to the terminal saturation law under a fixed small-signal program. [Area and throughput frontier](portfolio.json) · [Legal aligned-matrix range](legal-matrix-dynamic-range.json).

The branch weak-field screen recorded 185,449 candidate draws as of 2026-11-28T10:09:03.056221+00:00. The detailed full-field and timing searches are archived in the per-family numerical ledgers. This export uses the physically evaluated results available by 10:09:11 UTC. [Run journal](activity.jsonl) · [Full frozen measurements](qualified-frontier.json).

## Finite shutters, gain saturation and cascades

| IQ256 hardware or matrix case | Simulated vectors | Read / guard edge (ps) | Core + gates (fJ/MAC) | Estimated area (mm²) | First / second in-slot RMS (%) | Min local dB |
|---|---:|---:|---:|---:|---:|---:|
| locked-iq256-10ps-edge | 16 | 10.0 / 10.0 | 4.63 | 99.24 | 11.1 / 15.3 | -0.031 / -0.076 |
| locked-iq256-33ps-shutter-source | 8 | 33.0 / 33.0 | 5.82 | 100.97 | 22.1 / 32.8 | -1.286 / -1.391 |
| locked-iq256-gain-phase-alpha3 | 12 | 0.0 / 1.5 | 4.09 | 94.09 | 11.6 / 16.6 | 0.236 / 0.134 |
| locked-iq256-6p6dB-noise | 16 | 0.0 / 1.5 | 4.04 | 94.09 | 11.5 / 16.2 | 0.109 / 0.005 |
| locked-iq256-small8p5pJ-gain-phase-alpha3 | 12 | 0.0 / 1.5 | 4.26 | 94.09 | 13.8 / 21.0 | 0.352 / 0.186 |

The frozen 128-wide real-only control also passed the actual output fields through four unrelated dense matrices. At 16 vectors per stream and two streams, RMS progressed through 9.8%, 13.8%, 17.5% and 19.9%. Local projected gain can stay near unity while cumulative analog error increases. [Four-stage control](cascade-and-stress.jsonl).
The 4-stage IQ256 control returned 10.8 / 15.5 / 18.7 / 21.2% RMS on 8 vectors. [Raw independent matrix run](adaptive-validation.jsonl).

Supplying compiled 8+8-bit complex source coefficients once per W moves 15.88 external bits per real MAC for fresh matrices and 0.165 bits/MAC at 96-vector residence. In the latter case the full-ideal-carrier energy permits at most 8.72 fJ per supplied bit if the entire service is to reach 10 fJ/MAC. The fresh protected-core allowance is only 0.033 fJ/bit; its full-ideal-carrier model already exceeds the target before writing. An externally supplied analog optical comb can use a different transport implementation. [External program ledger](external-program-traffic.json).

A four-ordinary-rail 256 × 256 control uses 16 programmable DFG guides and four terminal SOAs. Its complete 96-vector replay gave 12.90% / 18.65% in-slot RMS, +0.188 / +0.116 dB local gain minima, 4.57 fJ/MAC with 1 V gates, and 14.70 fJ/MAC with ideal reservoir replenishment. It supplies 15.28 TOPS over an estimated 101.82 mm². The quadrature-packed two-rail design uses two additional fixed-tone DFG guides, halves the number of SOAs, and roughly doubles matrix operations per unit area. [Completed native-rail controls](adaptive-validation.jsonl).

A separate finite terminal gate in gate-after-filter-4ps-margin0.7-capture0 yields 11.3 / 15.4% in-slot and 11.9 / 16.1% three-period RMS, with 4.26 fJ/MAC in protected work and gates, or 8.75 fJ/MAC in the ideal full-carrier model. Optical-cell area is 95.04 mm² on 8 simulated vectors. [Finite gate records](terminal-after-filter.jsonl).

A separate finite terminal gate in gate-after-filter-4ps-margin0.7-capture10 yields 11.6 / 16.4% in-slot and 12.7 / 17.2% three-period RMS, with 4.85 fJ/MAC in protected work and gates, or 9.43 fJ/MAC in the ideal full-carrier model. Optical-cell area is 100.19 mm² on 8 simulated vectors. [Finite gate records](terminal-after-filter.jsonl).

The energy comparison versus a measured total amplifier supply is plotted in [terminal rail and occupied area](frozen-energy-area.png).

The branch recorded 5,046 completed multistage observations with sampled-field RMS, representing 5,021 distinct recorded architecture, configuration, front and case signatures. Of these observations, 42 explicitly replayed at least 96 calls. [Counts and definitions](curated-shortlist.json).
