# Four scalar guides with fixed input delays

A passive 50:50 splitter divides a 40 ps native packet into a short arm and an arm delayed by another 40 ps. A timed 2×2 merger emits the two periods consecutively, each with field amplitude x/√2. The relative optical carrier phase at their join must be trimmed. A static fanout then feeds the four branches through unequal delays. A branch receives its own fraction of both periods until its data exchange switch admits the working window. Use the same 16 active and two clearing phases, 333.333 ps data lap and 1.2 ns issue period as the 21-switch design. Each PPLN guide remains scalar type-II DFG.

| Branch | Trunk delay above common flight | Section of shared packet sent into the ring |
|---|---:|---|
| A | 30 ps | 0–49.375 ps |
| B | 20 ps | 10–59.375 ps |
| C | 10 ps | 20–69.375 ps |
| D | 0 ps | 30–79.375 ps |

All data exchange gates open together 30 ps after the shared packet starts, including the common flight allowance. The launch offsets rotate the Fourier basis. Each branch’s pump envelope receives the same cyclic advance as its data, and programmable phase compensates its static carrier offset. The 0.625 ps differential slip still produces the remaining 15 order changes. All four idlers can therefore leave their guides on the same 40 ps window. Their amplitudes add coherently with one four-to-one combiner. The stage uses eight native exchange gates, four visible flush gates, one timed splice and one output shutter. Direct mask delivery eliminates the four visible flush gates and their storage rails.

The shared 80 ps bus occupies a separate input route. Each ring sees just the chosen 49.375 ps window at full switch transmission. The unused portions of the external bus partly coincide with the circulating fields. In A and B the overlap is 13.33 and 3.33 ps on visit 11, numbered from zero. In C and D it is 2.71 and 12.71 ps on visit 7. At these times the S-EX switch is holding its ring field. Finite extinction couples a fraction of the wrong vector into that field. At 40 dB, a finite-packet undepleted stimulated calculation on two dense matrices and 51 independent interior vectors each gave 0.442% single-stage field RMS contamination and at most 0.726% for an individual vector. At 30 dB the RMS was 1.40%. Both runs preserve the carrier phases chosen for this test. [Input-bus crosstalk schedule](static_crosstalk.json)

## Optical comparison at 833 million vectors/s

The source normalization, splice transition across the two 40 ps copies, crop-switch transitions, trunk loss, full-packet native filter, retuned gain and pump depletion are included. At 96 vectors per matrix, three streams, four dense matrix pairs and 180,000 input photons per unit tooth, the single-stage real-basis fit error stayed below 10⁻⁶ in the cheaper trim panel. The two-stage Monte Carlo replay has the same operating point as the 21-switch case. Its energy charges the pump source and the incremental optical amplifier. It tests one admitted window per vector. The independent cross-slot simulation above isolates residual leakage due to other bus windows.

| 14-switch resident layout | Worse-stage core fJ/MAC | Two-stage full-packet field RMS | Minimum sampled native gain |
|---|---:|---:|---:|
| 29 dB SOA, +0.26/+0.29 dB above calibration | 8.84–9.12 | 13.57–14.26% | −0.196 dB |
| 29 dB SOA, +0.42/+0.60 dB above calibration | 9.18–9.47 | 16.85–17.67% | +0.055 dB |

The first gain trim used precisely the same stage settings as the lower-cost 21-switch comparison. The second was tuned on this static-input panel and rechecked on two fresh matrix pairs. The new pairs gave 9.34 and 9.41 fJ/MAC, full-packet RMS 17.25% and 17.45%, and minimum sampled gains +0.091 and +0.150 dB. Stronger matrix operator norms and weak inputs remain separate operating regimes. [Held-out matrix pairs](static_holdout.jsonl) The reduced part count consumes more pump energy because it splits the packet power between two copies. The 21-switch design puts only part of the short head into its guard path. [Four-pair matched tests](static_input.jsonl) · [Gain-margin study](static_margin.jsonl)

A separate two-pair comparison changes only the assembled pump return or bypasses the pump storage coupler completely. Each extra loss entry charges both proposed vertical transfers on each turn. The directly supplied case delivers one full programmed incident pump on every visit without a storage-coupler cold-fill penalty.

| Source/return assumption | Lower trim, core fJ/MAC | Positive trim, core fJ/MAC | Positive trim, weakest sampled native gain |
|---|---:|---:|---:|
| Resident return at 1.28 dB, two extra 0.10 dB transfers | 9.43–9.54 | 9.78–9.89 | +0.072 dB |
| Resident return at 1.48 dB, two extra 0.20 dB transfers | 10.00–10.11 | 10.35–10.46 | +0.075 dB |
| Directly supplied masks, 10 optical gates | 24.01–24.19 | 24.36–24.54 | +0.121 dB |

[Pump-return and direct-delivery trials](static_return.jsonl) · [Gain-restored trials](static_return_retuned.jsonl) · [Geometric layouts](../placement/comparison.csv)

Reproduce the model with the numerical environment and the [three-wave helper](../../native-dfg-15min/loaded/README.md). Run `static_input.py`, `static_crosstalk.py`, `static_margin.py`, `static_margin.py --holdout`, `static_return.py` and `static_return.py --retuned` with one OpenBLAS thread per process.
