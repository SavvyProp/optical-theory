# Tile shapes, clock schedules and switch costs

At 1024×1024 a five-rail layout with three DFG guides per tile trades 365 mm² for 274 timing TOPS. At 2048×2048 a nine-rail layout with four guides per tile trades 1,376 mm² for 1,295 timing TOPS. These were the lowest scores on a preliminary electrical estimate consisting of the weak matrix pump plus 1 V switches. The geometry search also found considerably smaller cells and higher throughput densities. End-to-end energy, noise and gain depend on the physical replays in this campaign. [Selected designs and earlier fixed-clock controls](shortlist.json)

| N | Selection metric | Rails × guides per tile | Teeth/rail · GHz spacing | Laps | Matrix + gain guides | Cell mm² | Timing TOPS | TOPS/mm² | Matrix-pump + switch prior, fJ/MAC |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1024 | Minimum area | 5 × 1 | 210 · 15 | 210 | 25 + 5 | 139 | 47.8 | 0.34 | 33.0 |
| 1024 | Lowest preliminary electrical estimate | 5 × 3 | 210 · 15 | 70 | 75 + 5 | 365 | 274 | 0.75 | 2.62 |
| 1024 | Highest estimated density | 6 × 8 | 176 · 18 | 22 | 288 + 6 | 1,109 | 1,236 | 1.11 | 5.26 |
| 2048 | Minimum area | 9 × 1 | 232 · 13.5 | 232 | 81 + 9 | 389 | 157 | 0.40 | 114.6 |
| 2048 | Lowest preliminary electrical estimate | 9 × 4 | 232 · 13.5 | 58 | 324 + 9 | 1,376 | 1,295 | 0.94 | 4.79 |
| 2048 | Highest estimated density | 12 × 8 | 176 · 18 | 22 | 1,152 + 12 | 4,257 | 4,945 | 1.16 | 9.81 |

The time code reserves four sample positions around the switch edge on every rail. Each of the two widths uses all target coordinates, including unequal counts where needed. The five-rail example uses 206, 206, 204, 204 and 204 real coordinates. The nine-rail example uses 228 on seven rails and 226 on two. Both ends use the same optical code. [All-column tests and two independent dense layers](ideal-cascade.json)

## What scales

With H input and output rails, L guides per input/output pair and F teeth per rail, each of the H² block products has L return loops. Guide a handles input teeth a, a+L, a+2L and so on, and emits all F idler teeth. A relative delay of one tooth period divided by F per lap provides the Fourier phases needed for independently programmable weights. Each guide makes F/L productive visits. A matrix therefore takes H²F guide traversals regardless of L. One finished vector earns N² real MACs. For frame length V+C, V=F/L productive laps, C clear slots, lap period P in ps, and J uniformly interleaved packets, the vector issue period is (V+C)P/J and the useful rate is 2N² divided by that period in TOPS. Every shortlisted and frontier schedule was cross-checked with the archived collision checker, including an 8 ps switching guard. The newly shortened laps assume that the compact passive return can deliver the stated differential delay. [Search code and clock bounds](sweep.py) · [Packed area versus useful rate](area-throughput-frontier.csv)

**Controls and programmed weights.** Each active DFG guide has a timed load/release site. One ingress and one egress control per native rail give H²L+2H fast sites, separate from both the H²L matrix guides and the H optically pumped gain guides. For L>1 there are H local wavelength sorters, each of radix L, then passive spatial fanout. Each output combines HL fields. In the two preliminary-energy leaders this means 85/342 fast sites, 5/9 sorters and 15/36 fields per output. The 288/1,152-guide density leaders instead combine 48/96 fields per output. Large effective output fan-in is a passive combiner or multi-level tree with phase alignment. The ≤8 limit applies to physical wavelength sorters. Routing loss and phase drift across such large trees need device validation.

Each guide sees 2F+3 pump addresses, including two fit-guard addresses on each spectral edge. The full supplied program has H²F(2F+3) complex tooth slots across the V visits. The two preliminary-energy leaders use respectively 31,725 and 151,308 simultaneous guide–frequency slots and 2,220,750 and 8,775,864 complex slots per new W. An illustration pricing eight bits for amplitude and eight for phase yields 33.89 and 33.48 programmed bits per useful MAC with a fresh W per vector. At 96 independent vectors per W these become 0.353 and 0.349 bits/MAC. This is the cost boundary for a literal compiled weight writer. The independent real coefficient counts are 1,048,576 and 4,194,304, and different coding and source implementations can have different write traffic. External writing, phase-lock power and driving that source are outside the supplied optical-weight budget. [Machine-readable masks and guide accounting](shortlist.json)

## Finite terminated RF sensitivity

The compact model uses 1.9 mm gates at 1 V and 50 Ω. The following independent sweep used the archived segmented-electrode model, 23 V·mm, 65% wall efficiency, 0.15 dB/cm incremental optical loss, an 8 V source limit and 110 GHz electrical source pole. It tried 5–15 mm straight electrodes, one to four serially driven EO sections, two transition settings and four clock offsets. Candidates retained at least 20 dB plateau isolation, a three-ps switching margin, positive on-chip flight and a necessary straight-arm fit with a 0.4 mm bend radius. Optical deskew, line power and incremental attenuation enter the sensitivity. The searched choices are modeled RF assumptions. [Switch waveform, area and loss estimates](rf-sensitivity.json) · [RF sweep](rf_sensitivity.py)

| N | Tile | Compact gate-only fJ/MAC | Selected finite RF-only fJ/MAC | Weak weight pump + RF fJ/MAC | Occupied mm² with deskew | Timing TOPS |
|---:|---|---:|---:|---:|---:|---:|
| 1024 | 5 rails × 3 guides, F210 | 0.27 | 4.67 | 9.94 | 538 | 264 |
| 2048 | 9 rails × 4 guides, F232 | 0.29 | 5.01 | 13.87 | 2,084 | 1,250 |
| 1024 | 8 rails × 3 guides, F132, 24 GHz | 0.42 | 7.29 | 11.43 | 1,228 | 559 |
| 2048 | 16 rails × 3 guides, F132, 24 GHz | 0.41 | 7.18 | 15.45 | 4,625 | 2,237 |

These four selected rows use 5 mm electrodes with two sections per drive line. The table replaces the compact switch charge and increases the weak-pump estimate for the additional optical losses. Terminal optical restoration, loaded nonlinear errors and static electronics are separate. Its values apply to these configurations and to the archived RF model. The energy ranking can change with source coupling, pump depletion, actual modulation efficiency and output-gain requirements.

## Capacity, assumptions and reproducibility

The sweep retained 41,353 schedules at N=1024 and 81,986 at N=2048 across the four-dark-slot interface and a separate zero-dark control. It searched H through ceil(N/32), local radices 1, 2, 3, 4, 6 and 8, up to four physically divisible tooth counts around each rail width, 12.5–100 GHz or the source-limited half-GHz pitch, one to eight packet streams, one to four clear slots, and 120–400 ps physically costed lap candidates. Each source is capped at 516 pump teeth and 6.5 THz. The 2×2 router uses the archived delay interleaver. Larger routers use the archived pitch-dependent area proxy. Matrices smaller than a given spatial capacity leave spare coordinates idle. The sizing assumes adjacent multipliers can occupy whitespace, excludes fiber spools and includes external coupling sites. Design-specific crossing, RF routing, packaged fan-in, restorer capacity and lithographic tolerances would need extraction.

In this four-dark-slot family the widest **geometry-only** cells that fit 50 and 100 mm² are respectively 504×504 and 1008×1008. Both need 256 visits per matrix guide. Complete 1024 and 2048 cells give zero installed TOPS at either reference budget with this native code. The alternate zero-dark-slot four-rail 1024 cell reaches 97.9 mm². Its 256 passes incur 101.6 preliminary fJ/MAC before restoration, and removing the switching reserve changes the waveform. [Fixed-area capacity bounds](native-capacity-at-area.json) · [Capacity census](area_capacity.py)

The electrical screen uses the archive weak-program normalization for row-normalized W, projected 0.032/pJ conversion at 25 GHz, 0.15 dB/visit, 1.08 dB pump-return loss, 25% laser efficiency, and the frozen 29.52 dB gain request. Its preliminary number covers the recirculated matrix pump and terminated switches. The actual optical cost to produce that output gain is absent from that number. Each geometry finalist's ideal compiler was separately tested on all logical input columns for two independent random matrices and on a three-vector optical cascade. The largest field/coefficient residual in these checks was below 6×10⁻¹⁴. [Ideal reconstruction and field replay](ideal_checks.py)

A separate time-folded construction fits the counted sites of a serialized 1024 or 2048 MVM in about 47.8 or 98.6 mm² depending on the physical tile. Its passive data-loop gain, switched weights and complete precision are open. [Coherent partial-output schedule and cost](folded.md)

## Joint active guide and passive return

For six guides per tile, 132 data teeth and 22 loops, 167 active guide geometries/lengths/orientations were drawn from the three archived joint-dispersion studies, including shorter variants. Each viable guide received a new common modal return with positive lengths, a 9 mm RF gate and TE₀/TE₁ support out to 5.2 times the native half band. The two search pitches used 12.5 GHz/280 ps and 16 GHz/250 ps. They yielded 302 and 264 solved passive routes. The 42 and 40 finalists respectively had their exterior-idler-aware pump inverse recomputed at **every** pump sum, including a second search restricted to unsegmented guides with low peak inverse gain. The score includes transition loss and cold active-guide attenuation on each of the 22 traversals. [Search script](material-choice.py)

At 16 GHz the energy-selected guide has a 3 mm active length divided into two poling sections. Its complete inverse costs 1.78 times the ideal mean program power, with a worst inverse-column power of 1.37. The alternate 0.75 mm single-section guide reduces these to 1.09 and 1.11 at a weaker net nonlinear slope. At 12.5 GHz the respective pairs are 1.66/2.71 and 1.05/1.05. These are linear compilation costs. Loading the complete nonlinear and RF model provides the separate precision, gain and energy checks. [16 GHz energy-selected card](material-F132-p16-t250-energy.json) · [16 GHz lower-peak card](material-F132-p16-t250-peak.json) · [12.5 GHz energy-selected card](material-F132-p12.5-t280-energy.json) · [12.5 GHz lower-peak card](material-F132-p12.5-t280-peak.json)

Complete 1024×1024 RF and material replays used eight rails, six matrix guides per tile and a pair of independent dense matrices. Each row sampled three vectors. Energy amortizes the first matrix pump launch over 96 independent vectors and the restoration source over its separate 2048-call residence. Actual cold short-burst energy is available separately in each replay file.

| Guide and operating point | Worst layer fJ/MAC | RMS after stages 1 / 2 | Minimum local gain by stage | Modeled area | Timing TOPS |
|---|---:|---:|---:|---:|---:|
| 12.5 GHz, 0.75 mm, 41 dB nominal | 49.08 | 9.18% / 12.74% | +0.12 / +0.09 dB | 1,974 mm² | 651 |
| 16 GHz, 0.75 mm, 39 dB nominal | 55.38 | 9.61% / 13.67% | +0.14 / +0.12 dB | 1,924 mm² | 729 |
| 16 GHz, 1.5 mm, 42 dB nominal | 18.82 | 10.59% / 15.25% | +0.24 / +0.20 dB | 1,985 mm² | 729 |
| 16 GHz, 3 mm, 39 dB nominal | 22.58 | 55.55% / 87.95% | +0.27 / −0.03 dB | 2,437 mm² | 729 |

At 16 GHz, the 0.75 mm and 3 mm designs consume the same 11.47 fJ/MAC for RF and 0.66 for restoration. The 3 mm design reduces matrix pump energy from approximately 43.2 to 10.4 fJ/MAC. Its error makes it unsuitable for the archived precision target at the tested settings. [12.5 GHz positive-gain replay](material-peak-replay.json) · [16 GHz short-guide replay](../wide/material-F132-p16-t250-peak-H8-wave.json) · [16 GHz two-section replay](../wide/material-F132-p16-t250-energy-H8-wave.json)

Restricting the worst full inverse-column power to 1.5 and selecting the best effective slope with one active section yields a 1.5 mm guide at 16 GHz and a 2.0 mm guide at 12.5 GHz. At 16 GHz, the 1.5 mm guide has 0.064 ps pump and −0.475 ps idler walk relative to the signal, with a maximum fitted return-phase residual of 0.00015 rad. Its full playback uses an 11 mm restoration guide at 42 dB nominal gain. The worst layer's 18.82 fJ/MAC includes 6.35 matrix pump, 1.00 restoration and 11.47 RF. Its RMS exceeds the 10% and 15% reporting bands by 0.59 and 0.25 percentage points respectively. [One-section 16 GHz card](material-F132-p16-t250-single.json) · [Matched three-vector trial](../wide/material-F132-p16-t250-single-H8-wave.json) · [One-section 12.5 GHz card](material-F132-p12.5-t280-single.json)
