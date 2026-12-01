# Scaling the SFG multiplier beyond 48×48

The [128 × 128 optical layout and follow-up results](../../../design/fourier-mvm-128.md) include completed integrated eight- and sixteen-branch runs, as well as a full-basis test of the eight-branch design.

Each width is one full dense matrix operating on the same native comb format at its input and output. In the ordinary-diagonal compiler every pass uses one pump coefficient for each signed offset from −(N−1) to N−1. One spectral band has 2N−1 programmable teeth and spans (2N−2) times the tooth spacing. The original two-band layout programs two such masks per guide traversal, separated by a guard interval. Together the two bands span (5N−2) times the spacing. At 25 GHz, a 6.5 THz source therefore allows width 52 with two bands and 131 with one. All tooth counts here refer to addressed carriers per pulse. The spectrum of the repeating modulated pump can contain more resolved lines. [Compiler](../semantic/sfg/ordinary_diagonals.py) · [Spectrum audit](../semantic/sfg/046-resolved-spectrum-versus-addressed-carrier-budget.json)

## Loaded full-waveform comparison

We ran the scalar width-96 architecture at the width-72 reference settings with a 25 GHz grid, 150,000 photons per unit tooth, nominal 27 dB output gain, calibrated amplifier state, 10 pJ amplifier saturation energy and 1 Gvector/s. There is one pump band per guide. Width 72 uses six SFG guides and width 96 uses eight. Both use one DFG output guide and two DFG output visits per vector. The width-96 pump uses 191 addressed teeth across 4.75 THz; the raw generated band spans 7.125 THz. The 96 independent MACs per SFG traversal and nine installed guides give 1.024 trillion useful MAC/s per installed nonlinear guide under the simulated timing schedule. [Timing and optical model](../semantic/sfg/integrated_native.py) · [Width-72 data](../semantic/sfg/integrated-native-panel.jsonl)

| 96×96 operating point, seed 101 | Stage 1 / stage 2 fJ per real MAC | Two-stage field RMS | Worst sampled gain |
|---|---:|---:|---:|
| Archived conversion, 17 columns per matrix | 26.13 / 26.59 | 9.89% | −0.096 dB |
| Four times archived conversion, 17 columns per matrix | 7.85 / 7.98 | 10.36% | −0.096 dB |
| Archived conversion, fresh matrix at each of two calls | 81.84 / 83.93 | 10.18% | +0.041 dB |

Each row tests two independently programmed stages on three input streams. The fresh-weight case uses a short sequence and physically changes the two matrices. The optical wall-energy ledger charges the weight pump, fixed DFG pump and restoring amplifier. It assumes prepared pump masks and omits per-matrix calibration, shaper and control energy. The larger integrated 128×128 run reached its 115-second execution limit. [Width-96 archived slope](n96-k8-same17-1x.json) · [Width-96 enhanced slope](n96-k8-same17-4x.json) · [Fresh sequence](n96-k8-fresh2-1x.json) · [Reproduction program](scalar_probe.py)

We then held one revised width-96 operating point fixed across three matrix pairs: 4× conversion, 26 dB nominal gain, 165,000 photons per unit tooth, 0.15 dB extra gain margin and 0.78 return-coupler setting. Stage costs spanned **9.17–9.54 fJ/MAC**. The respective pairs had 11.07%, 10.33% and 9.89% two-stage error and worst sampled projected gains of −0.014, −0.051 and −0.168 dB. The first pair used the seed of the original width-96 probe; the other two used different seeds. All three shared-weight runs missed the 0 dB minimum. [Seed 101](n96-k8-same17-4x-gain26-photons165000-margin0.15-return0.78-seed101.json) · [Seed 159](n96-k8-same17-4x-gain26-photons165000-margin0.15-return0.78-seed159.json) · [Seed 261126](n96-k8-same17-4x-gain26-photons165000-margin0.15-return0.78-seed261126.json)

## Widths up to 256

The campaign's earlier single-band sweep used a simpler output-converter, gain and pump-return model with 17 independent columns per matrix and a replicated 1 Gvector/s schedule. The compiler ran two fitting epochs. Values in this table assume four times the archived conversion at 25 GHz. The model reduces conversion per joule in proportion to the spacing when it lengthens the packets.

| Width | Pump teeth | Pitch, GHz | Fresh fJ/MAC | Shared fJ/MAC | Two-stage field RMS |
|---:|---:|---:|---:|---:|---:|
| 96 | 191 | 25 | 23.51 | 12.92 | 14.93% |
| 128 | 255 | 25 | 21.14 | 10.48 | 13.64% |
| 192 | 383 | 17.02 | 31.63 | 15.18 | 17.77% |
| 256 | 511 | 12.745 | 35.92 | 17.08 | 30.23% |

The 128×128 source spans 6.35 THz, and its raw idlers span 9.525 THz. At 256×256 the pitch falls to fit the 6.5 THz pump envelope, and the raw band spans 9.75 THz. This sweep establishes a cost/precision tradeoff on sampled matrices. [Scaling trials](../semantic/sfg/pitch-scaling-panel.jsonl)

A separate way to keep a 256×256 matrix at 25 GHz is to use cyclic diagonals and fold the upper idler band onto the lower band. This uses 256 programmable pump teeth over 6.375 THz, 511 raw idler frequencies over 12.75 THz, and 256 SFG guide traversals per vector. Three pairs of independently drawn dense matrices passed ideal full-basis tests, with relative two-stage field error below 10⁻¹³ on four complex input columns per pair. This check assumes calibrated linear propagation and ideal folding. Energy and accuracy with finite pump, physical DFG folding and loaded gain remain open at this width. [Width-256 basis checks](cyclic-256-basis.json) · [Cyclic compiler](../../../models/grouped_circular.py)

## Why the width-48 example uses two SFG guides

The compiler distributes 48 Fourier components over spatial guides, frequency bands and time. For K guides and L bands per guide the longest branch needs ceil(48/(KL)) visits. With one optical polarization and the ordinary-diagonal layout, the 6.5 THz source allows two bands per guide (5.95 THz). Three bands require 9.55 THz. At 1 Gvector/s, 12 ps gate settling, a guarded 40 ps packet and at least one slot for clearing residual fields, three concurrent components give 16 visits per guide and need at least 17 slots. Only 15 fit in the frame. Four concurrent components give 12 visits per guide and satisfy the modeled calendar. Two spatial branches with two bands each therefore minimize SFG guide count within these assumptions. Each layout below also uses one DFG output guide. [Clock model](../semantic/sfg/interleaved_loops.py) · [Frequency layout](../semantic/sfg/ordinary_diagonals.py)

We compared the same three dense matrix pairs and column streams (seeds 101, 159, 261126) with the integrated pump-return and amplifier model. Each matrix is shared over 17 columns. All geometries use the same 4× conversion, nominal +25 dB amplification, 100,000 photons per unit tooth, 0.03 dB per gate, 0.03 dB/cm delay loss, 40 dB gate extinction and four DFG traversals per band. Energy is the larger stage cost in each trial, in wall fJ per useful real MAC; it excludes shaper updates, controls and amplifier standby.

| SFG guides × bands per guide | Visits per SFG guide | Pump span | Modeled fJ/MAC across seeds | Two-stage RMS across seeds | Worst sampled useful gain |
|---|---:|---:|---:|---:|---:|
| 2 × 2 | 12 | 5.95 THz | 10.32–10.47 | 8.75–9.25% | −0.169 dB |
| 3 × 2 | 8 | 5.95 THz | 11.09–11.20 | 8.39–8.85% | −0.176 dB |
| 4 × 1 | 12 | 2.35 THz | 14.17–14.57 | 8.24–8.76% | −0.148 dB |

All nine trials recorded negative projected gain on at least one input. In an earlier comparison that increased optical losses and gate leakage, three guides with two bands used 22.48 shared fJ/MAC versus 25.17 for two guides with two bands. That separate model used a simpler pump-return calculation. [Two-guide baseline](../semantic/sfg/integrated-native-panel.jsonl) · [Three-guide tests](n48-k3-l2-branch-comparison.json) · [Four-guide tests](n48-k4-l1-branch-comparison.json) · [Loss and leakage sweep](../semantic/sfg/clearance-interleaver-panel.jsonl)

## One compute guide at a lower input rate

The 1 Gvector/s figure is a comparison benchmark for installed guide count and throughput. Earlier timing studies include slower operating points. A single spatial SFG path can execute all 48 masks, and there is no spatial splitter/combiner for the data. Two spectral bands program two masks per visit. All cases here retain the separate optical DFG readout. [Archived Hankel timing estimate](../../../archive/2026-11-25-mvm/notes/scattering_multipliers.md) · [Spatial model's configurable vector rate](../../../models/spatial_system.py) · [Earlier multipass rate comparison](../../../design/multipass-schedule.md)

At 500 million input vectors/s the single-guide, two-band schedule has 24 SFG visits per vector, a 320 ps loop and 8.83 ps core timing margin. Eight DFG visits in the output guide return the two bands to the native comb. Several packets are in flight. With a single pump band, 48 SFG visits plus four DFG visits can be scheduled at 200 million vectors/s. The useful first-order zero-margin core ceilings in the same clock model are 562 and 224 million vectors/s, respectively. The corresponding two-band and single-band source spans are 5.95 and 2.35 THz. [Clock implementation](../semantic/sfg/interleaved_loops.py) · [Slower-clock experiment](single_compute_guide.py)

We reran the loaded two-stage model at width 48 with the same dense matrix pair (seed 101), 17 independent columns per matrix, three streams and a calibrated output amplifier. We assumed 0.8 dB stored-pump loss per ns and exponential recovery of amplifier gain with 0.35 memory per ns. The 1 Gvector/s control reproduced the archived energies, gain and RMS. Assuming a slower return increases pump loss is a physical design choice; a different store requires its own measured loss. The estimates charge the optical pump and incremental amplifier wall energy. Weight preparation, control electronics, amplifier standby and matrix calibration are excluded.

| SFG guides + DFG guides | Pump bands | Mvectors/s | Conversion slope | Stage 1 / stage 2 fJ/MAC | Two-stage RMS | Minimum sampled gain |
|---|---:|---:|---:|---:|---:|---:|
| 2 + 1 | 2 | 1,000 | 4× | 10.32 / 10.19 | 9.25% | −0.169 dB |
| 2 + 1 | 2 | 500 | 4× | 12.11 / 11.96 | 9.17% | −0.151 dB |
| 1 + 1 | 2 | 500 | 4× | 20.20 / 21.32 | 11.11% | −0.182 dB |
| 1 + 1 | 2 | 500 | 1× | 73.58 / 78.04 | 9.72% | −0.144 dB |
| 1 + 1 | 1 | 200 | 4× | 71.63 / 66.19 | 82.06% | −8.018 dB |

The 500 Mvector/s comparison isolates the change in spatial guide count at the same input rate. Extending the two-band loop from 12 to 24 visits adds 12 data hops at 0.4 dB and 12 idler hops at 0.5 dB before gate losses. The corresponding extra losses are 4.8 dB for the surviving data and 6.0 dB for the earliest idler contribution. [One-core two-band waveform](n48-k1-l2-500mvec-4x-seed101.json) · [Two-core matched-rate waveform](n48-k2-l2-500mvec-4x-seed101.json) · [Single-band waveform](n48-k1-l1-200mvec-4x-seed101.json) · [Archived-slope comparison](n48-k1-l2-500mvec-1x-seed101.json)

Additional one-compute-guide tests added a positive gain margin. At 1× conversion, a 0.2 dB adjustment raised the minimum sampled gain to +0.022 dB while increasing two-stage RMS to 11.93%. At 4× conversion, 140,000 photons per unit tooth, 26 dB nominal gain and 0.25 dB margin, two matrix pairs gave 16.55–16.80 fJ/MAC across stages and 13.70–14.37% pair RMS. One pair reached +0.038 dB minimum sampled gain. [Archived-slope gain adjustment](n48-k1-l2-500mvec-1x-seed101-gain25-margin0.2-photons100000.json) · [Higher brightness, seed 101](n48-k1-l2-500mvec-4x-seed101-gain26-margin0.25-photons140000.json) · [Higher brightness, seed 159](n48-k1-l2-500mvec-4x-seed159-gain26-margin0.25-photons140000.json)

One physical nonlinear guide for the entire MVM would time-share the SFG and DFG operations. A conservative illustrative schedule uses separate compute and readout windows for one packet: perform 24 SFG passes, store the sorted idler bands, switch pumps, and perform 4+4 DFG passes into the native output. At 50 Mvectors/s there are 20 ns per vector; 32 visits spaced by 320 ps consume 10.24 ns of slot budget. Sharing requires the same interaction region to phase-match both broadband operations with the proper modes and enough isolation, delay and routing margin to use the residual time. The two-guide simulations above do not propagate that shared hardware. Cascaded SFG and DFG have been demonstrated in one PPLN guide for wavelength conversion. [Xiang et al., Physical Review A (2018)](https://doi.org/10.1103/PhysRevA.97.063810)
