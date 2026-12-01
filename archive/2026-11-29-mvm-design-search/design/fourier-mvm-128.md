# An optical layout for a 128 × 128 Fourier-component MVM

![A 128-tooth native input feeds sixteen parallel recirculating SFG branches. Their phase-registered idlers are combined, filtered and translated by a DFG guide back onto the original frequency grid. Insets show a branch loop and the frequency bands.](fourier-mvm-128.png)

[16-branch schematic, SVG](fourier-mvm-128.svg) · [Compact 8-branch schematic, SVG](fourier-mvm-128-compact.svg)

## Optical path

1. **Distribute the input.** The external vector is a 40 ps field packet with 128 complex amplitudes on a 25 GHz grid. Signed real values use the two opposite phases of a common reference. A shared delay and tap extend the internal packet with a 2.19 ps guard in the 16-branch drawing. Fifteen balanced couplers form a 1:16 tree that delivers the whole input comb to each branch with field amplitude scaled by $1/4$.
2. **Compute sixteen partial vectors.** Each branch has one sum-frequency-generation (SFG) waveguide. A wavelength multiplexer brings together the data comb, an independently supplied weight comb, and the circulating sum-frequency field (idler). On each of eight visits a different 255-tooth mask programs one Fourier component of the matrix. A wavelength demultiplexer separates the three fields after the guide. The surviving data and raw idler circulate, with the idler path **0.3125 ps shorter** per return. This relative delay makes contributions from successive visits add with the required tooth-dependent phases.
3. **Align and sum.** A timed gate drops the idler after the last visit. Each branch applies its fixed spectral phase ramp and carrier phase trim, with packet arrival times matched at the combiner. A balanced 16:1 tree adds the *fields* into one port with a $1/4$ branch coefficient. The other ports carry the orthogonal combinations. One shared optical bandpass selects the middle 128 idler teeth after combination. The physical filter needs an accurate transition between adjacent 25 GHz teeth and controlled phase across its passband.
4. **Return to the native wavelength.** The selected band goes through one difference-frequency-generation (DFG) guide twice. One phase-locked readout tone translates all 128 teeth together. The idler and the developing native field return for the second interaction. A wavelength separator routes the recovered comb to an optical amplifier, which restores the output level. The port uses the input's carriers, spacing, phase convention and 40 ps window. The data stays optical through the output amplifier. The simulation below reports output gain and field error separately.

**Where the matrix resides.** Branch $b=0,\ldots,15$ receives masks $m=8b,\ldots,8b+7$. Sixteen distinct optical pump streams share the same 255 carrier frequencies. This means 4,080 separately addressed complex pump-tooth settings at a simultaneous set of visits. The compact layout uses eight pump streams with 16 masks each, halving the concurrent controls. The drawing assumes the Fourier masks are supplied as optical weight packets. For repeated vectors, a wavelength-selective pump tap, a timed optical return and coherent refill send residual pump light back to the slot for the *same* mask. Changing the matrix requires new masks. Pump reuse and amplifier energy are charged in the numerical model. Mask synthesis or loading from raw matrix entries, per-matrix calibration, control electronics and amplifier standby need separate budgets. [Pump-return model](../results/multiplier-3h/semantic/sfg/calibrated_return.py) · [Stage energy ledger](../results/multiplier-3h/semantic/sfg/integrated_native.py)

## Which frequencies implement a matrix entry?

Let $f_s$ be the lowest native signal frequency, $f_p$ the center of a weight mask, and $\Delta=25$ GHz. The spans are first-to-last addressed frequencies. The spectral strokes in the drawing are schematic. Pulse shaping, switching and finite packet windows can produce additional resolved spectral lines.

| Field | Frequency | Teeth | Span |
|---|---|---:|---:|
| Native input | $f_s+j\Delta,\quad j=0,\ldots,127$ | 128 | 3.175 THz |
| Weight mask on one visit | $f_p+d\Delta,\quad d=-127,\ldots,127$ | 255 | 6.350 THz |
| Raw SFG output | $f_s+f_p+q\Delta,\quad q=-127,\ldots,254$ | 382 | 9.525 THz |
| Selected idlers | $f_s+f_p+r\Delta,\quad r=0,\ldots,127$ | 128 | 3.175 THz |
| Native DFG output | $(f_s+f_p+r\Delta)-f_p=f_s+r\Delta$ | 128 | 3.175 THz |

Using the archive's nominal photon energies gives a concrete wavelength plan with native light centered near **1540 nm**, the weight and readout pumps near **860 nm**, and useful idlers near **552 nm**. Periodically poled lithium niobate is one candidate for the nonlinear sections. Each SFG branch would need mode overlap, phase matching and controlled group delay over its programmed band. The separately poled DFG section only has to translate the selected band with its fixed read tone. [Wavelength constants](../archive/2026-11-25-mvm/notes/two_beam_mvm.py)

For example, input tooth $j=10$ contributes to output tooth $r=37$ using pump offset $d=27$. Input tooth 11 contributes to that **same** output using offset 26. One pass uses the same coefficient wherever a given offset occurs. The 128 Fourier masks and the changing phase of each idler tooth together produce different matrix weights at every row and column. DFG multiplies each idler field by the conjugate of the *known readout tone*, preserving the complex phase and ordering of the computed vector after a common phase calibration.

The source envelope is 6.5 THz. At width 128 a single ordinary-diagonal mask fits with 0.15 THz between that ceiling and its addressed span. The guarded two-band layout used at width 48 would require 15.95 THz at width 128. The data stays full-width in every branch. The SFG model propagates a 9.525 THz raw-idler span. Its wavelength-dependent conversion, dispersion and loss are device characterization requirements. [Frequency compiler](../results/multiplier-3h/semantic/sfg/ordinary_diagonals.py) · [Width study](../results/multiplier-3h/post-window-width/README.md)

## How the masks produce an arbitrary matrix

Define $g_d[r]=W_{r,r-d}$ where the column exists, and zero elsewhere, with $N=128$. Program mask $m$ with the Fourier coefficient of each ordinary matrix diagonal,

$$
a_m[d]=\frac{1}{N}\sum_{t=0}^{N-1} g_d[t]\exp(2\pi i mt/N).
$$

For a single visit, SFG puts $z_m[r]=\sum_j a_m[r-j]x_j$ onto idler tooth $r$. With branch and carrier phases registered, the optical field sum gives

$$
y_r=\sum_{m=0}^{N-1}\exp(-2\pi i mr/N)\,z_m[r]=\sum_{j=0}^{N-1}W_{rj}x_j.
$$

This follows by Fourier inversion on each diagonal. The electrical Fourier transform belongs to mask preparation if the starting representation is raw matrix entries. In the optical path the phase ramps come from delays. The shift per SFG return is $1/(N\Delta)=0.3125$ ps relative to the signal. Adjacent eight-component branches require a relative registration ramp equivalent to **2.5 ps**, or **5 ps** in the compact layout. A true-time-delay implementation must also align the packet envelopes, or a calibrated spectral phase register can implement the ramp with matched envelope latency. A single carrier phase trim leaves the slope across the comb uncorrected. The compiler pre-emphasizes the masks for path losses and adjusts them for finite conversion. [Basis verification with dense signed-real and complex matrices](../results/multiplier-3h/post-window-width/fourier128_basis.json) · [Reproduce the test](../results/multiplier-3h/post-window-width/fourier128_basis.py)

## Guide utilization and timing

| Quantity per 128 × 128 MVM | Compact 8-branch layout | 16-branch layout shown above |
|---|---:|---:|
| Installed SFG + DFG guides | 8 + 1 | 16 + 1 |
| SFG visits per branch | 16 | 8 |
| SFG + DFG visits per vector | 128 + 2 | 128 + 2 |
| Independent input–weight MACs per SFG visit, averaged across the MVM | 128 | 128 |
| Useful MAC/s per installed nonlinear guide at 1 Gvector/s | 1.82 trillion | 0.96 trillion |
| Scheduled internal loop waits per vector | 5.63 ns | 2.80 ns |

The 1 Gvector/s clock is a comparison point. Packets overlap in flight. Both cores have a 352.94 ps loop round trip. The 16-branch layout has a 42.19 ps guarded packet and 4.64 ps of timing margin after 12 ps gate settling. The compact layout has a 44.69 ps packet and 2.14 ps margin. The two-pass DFG loop adds one 333.33 ps wait. The stated wait excludes straight-through propagation, phase registration, filters and amplifier delay. The full 16,384 real MACs are counted once in both designs. Each visit generates additional cross terms, including sidebands that the output filter rejects. [Core and readout calendars](../results/multiplier-3h/semantic/sfg/interleaved_loops.py)

## Simulated performance

Both ideal layouts reproduced all 16,384 entries of the same dense signed-real and dense complex matrices. The largest absolute field error over these tests was $2.8\times10^{-14}$. Separate complex probes verified that multiplying the input by $i$ also multiplies the native DFG output by $i$. [8-branch basis test](../results/multiplier-3h/post-window-width/fourier128_basis.json) · [16-branch basis test](../results/multiplier-3h/post-window-width/fourier128_basis_16.json)

The loaded simulations below apply **two independently programmed MVMs in series**, with one random pair of signed-real row-normalized matrices (seed 101), each held for 17 input vectors on three streams. The 4× assumption means a useful weak-conversion slope of 0.032 per pJ in SFG and DFG. It is a device target motivated by single-mode and narrow-band experiments. The 1× case uses 0.008 per pJ. Both coefficients require verification with simultaneous programmed teeth on the proposed guides. [Shaped-comb experiment](https://doi.org/10.1364/OPTICA.3.001300) · [Single-channel conversion measurement](https://doi.org/10.1038/s41534-023-00704-w)

| Installed guides | Slope | Wall fJ/MAC, stage 1 / 2 | Wall pJ/vector, stage 1 / 2 | Two-stage RMS field error | Worst sampled gain |
|---|---:|---:|---:|---:|---:|
| [8 SFG + 1 DFG](../results/multiplier-3h/post-window-width/n128-k8-same17-4x-gain27-photons150000-margin0.25-return0.72-seed101.json) | 4× | 7.59 / 7.63 | 124.3 / 125.0 | 14.23% | −0.043 dB |
| [16 SFG + 1 DFG](../results/multiplier-3h/post-window-width/n128-k16-same17-4x-gain27-photons150000-margin0.25-return0.72-seed101.json) | 4× | 8.69 / 8.61 | 142.4 / 141.0 | 13.43% | +0.024 dB |
| [8 SFG + 1 DFG](../results/multiplier-3h/post-window-width/n128-k8-same17-1x-gain27-photons150000-margin0.25-return0.72-seed101.json) | 1× | 26.25 / 26.09 | 430.1 / 427.4 | 13.74% | −0.006 dB |

These matched rows use 150,000 photons per unit input tooth, 27 dB nominal amplifier gain, a 0.25 dB calibration margin, 10 pJ amplifier saturation energy and 0.8 dB pump return loss between compatible reads. Wall energy is the sum of delivered weight and readout pump energy at 25% electrical-to-optical efficiency and incremental signal amplifier wall energy. Charging a cold weight pump on every input in the eight-guide 4× run instead gives **21.51 / 21.39 fJ/MAC** in the model's counterfactual ledger. That estimate reuses the same fitted matrices and optical states. A fresh-matrix loading and calibration experiment would carry additional costs.

The eight-branch option prioritizes guide count and energy at these settings. The sixteen-branch variant halves the longest data path and reaches nonnegative gain on this sample at the matched settings. Both exceed the roughly 10% two-stage precision target at these settings. Physical feasibility also depends on the useful complex transfer across the pump band and native DFG band, delay and carrier stability, out-of-band rejection, and the power and loss of the external optical mask supply.

### A higher-saturation output amplifier

For the featured circuit we also modeled an output amplifier with **30 pJ saturation energy**, keeping nominal gain at 27 dB. We set input brightness to 200,000 photons per unit tooth, gain margin to 0.12 dB and the pump return coupler setting to 0.78. These are design assumptions. The higher saturation energy allows the amplifier to restore bright vectors with less gain compression. Other assumptions, including 4× conversion and the 17-vector matrix reuse, are as above.

At these settings, the 16-branch design used **8.39 / 8.30 fJ/MAC** on matrix pair 101. The per-vector ledger for the first stage is **137.4 pJ**. Per MAC it includes 6.18 fJ for weight pumps, 0.51 fJ for the DFG pump and 1.69 fJ for the amplifier. Two-stage field error was **9.23%** and worst sampled gain was **+0.021 dB**. Charging a cold weight pump every time would instead give 25.71 / 25.12 fJ/MAC. These figures depend on prepared masks and the model's phase registration and filter transfer. A small positive sampled gain margin leaves little tolerance for additional insertion loss. [Loaded stage and pump ledgers](../results/multiplier-3h/post-window-width/n128-k16-same17-4x-gain27-photons200000-margin0.12-return0.78-seed101-sat30pj.json)

On an independent matrix pair (seed 159), the same 16-branch settings used **8.29 / 8.42 fJ/MAC** with **8.31%** two-stage field error. Worst sampled gain was **−0.097 dB**. Both pairs met the energy and precision targets. Only pair 101 met the 0 dB gain requirement on every sampled input. A gain setting that works across arbitrary matrices and sustained cascades remains unverified. [Independent loaded test](../results/multiplier-3h/post-window-width/n128-k16-same17-4x-gain27-photons200000-margin0.12-return0.78-seed159-sat30pj.json)

**128 × 128 gain trim.** Increasing the margin from +0.12 to +0.27 dB (an extra 0.15 dB on the calibrated setpoint) raised pair 159's minimum projected gain from **−0.097 to +0.005 dB**. Its two-stage error rose to 9.71%, and its energy to 8.35 / 8.53 fJ/MAC. An intermediate margin of +0.25 dB left −0.008 dB on its weakest input. The amplifier compresses under load, so a setpoint change and the resulting signal gain need not be equal. With the +0.27 dB margin applied to both pairs, all 204 sampled stage/vector projections had positive gain, but pair 101's field error rose from 9.23% to 11.12%. Its original setting already provided +0.021 dB minimum gain. These data support trimming by programmed matrix and checking precision on independent inputs. They cover two cascaded stages. [Pair 159, +0.27 dB](../results/multiplier-3h/post-window-width/n128-k16-same17-4x-gain27-photons200000-margin0.27-return0.78-seed159-sat30pj.json) · [Pair 101, +0.27 dB](../results/multiplier-3h/post-window-width/n128-k16-same17-4x-gain27-photons200000-margin0.27-return0.78-seed101-sat30pj.json)

At the **same 30 pJ settings and with the same matrix pair**, the compact eight-branch circuit used **7.40 / 7.42 fJ/MAC**. Its two-stage field error was **10.84%** and its worst sampled gain was **−0.061 dB**. The 16-branch circuit spends about one extra fJ/MAC on this pair to improve precision and gain. [Matched eight-branch run](../results/multiplier-3h/post-window-width/n128-k8-same17-4x-gain27-photons200000-margin0.12-return0.78-seed101-sat30pj.json)

To reproduce the loaded 16-branch case from the repository root, use Python with NumPy installed.

```bash
OPENBLAS_NUM_THREADS=1 python results/multiplier-3h/post-window-width/scalar_probe.py \
  128 16 same 17 --slope 4 --gain-db 27 --saturation-pj 30 \
  --brightness 200000 --gain-margin-db 0.12 --return-coupler 0.78 --seed 101
```

## Resizing to 64 × 64

At the same 25 GHz spacing, eight SFG guides can run the 64 Fourier components in eight visits each. One fixed-tone DFG guide returns the 64 selected idlers to the input comb. This gives nine installed nonlinear guides and 4,096 useful real MACs per vector. Each weight mask has 127 teeth across 3.15 THz. The raw SFG output has 190 teeth across 4.725 THz, of which the middle 64 are used. The input and restored output each span 1.575 THz. The differential idler advance becomes 0.625 ps per SFG lap. Both the width-128 and width-64 designs use the same external 40 ps packet window, per-tooth brightness convention and phase reference. The width-64 weak-field check recovered every matrix entry for a dense real and a dense complex matrix, with maximum absolute field error below $1.5\times10^{-14}$. [64-input basis tests](../results/multiplier-3h/post-window-width/fourier64_basis.json)

With the 128-stage settings held fixed (27 dB nominal gain, +0.12 dB gain margin, 30 pJ amplifier saturation energy, 200,000 photons per unit tooth, two visits to the output guide), the 64-stage model used **11.26–11.55 fJ/MAC**, or **46.1–47.3 pJ/vector**, across four stage measurements. The two matrix pairs gave **9.19% and 8.86%** two-stage field RMS error and minimum sampled gains of **+0.087 and +0.056 dB**. At the 1× conversion slope, seed 101 used 34.68–35.59 fJ/MAC. At 4×, charging a cold matrix pump on each vector would increase the cost to 27.64–28.54 fJ/MAC before mask loading. The estimates assume a resident matrix for 17 vectors except where marked cold. [4× pair 101](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain27-photons200000-margin0.12-return0.78-seed101-sat30pj.json) · [4× pair 159](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain27-photons200000-margin0.12-return0.78-seed159-sat30pj.json) · [1× control](../results/multiplier-3h/post-window-width/n64-k8-same17-1x-gain27-photons200000-margin0.12-return0.78-seed101-sat30pj.json)

Halving the width quarters the useful MACs per vector. The same fixed-tone DFG readout still consumes about 8.4 pJ per vector in the matched two-visit runs, so its contribution grows from 0.51 to 2.05 fJ/MAC. At the same per-tooth brightness the optical amplifier serves half as many output teeth, spreading its energy over one quarter as many MACs. Its first-stage contribution rises from about 1.69 to 3.4 fJ/MAC on pair 101. These costs explain why the smaller chip uses less energy per vector and more energy per MAC at matched settings.

### A four-pass DFG readout at width 64

The same nine guides can run eight SFG passes per branch and **four DFG passes** per vector. Accumulating the DFG conversion over four visits allows a weaker readout pump. With all other direct-shrink settings held fixed, the modeled terminal cost fell from **2.05 to 0.92 fJ/MAC**, and total energy fell to **10.31–10.61 fJ/MAC**. The four-pass terminal adds 1.06 ns of loop waiting per vector and sustains the same 1 Gvector/s interleaved schedule. [Four-pass readout, pair 101](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain27-photons200000-margin0.12-return0.78-seed101-sat30pj-dfg4.json) · [Pair 159](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain27-photons200000-margin0.12-return0.78-seed159-sat30pj-dfg4.json) · [Full-basis check with four DFG visits](../results/multiplier-3h/post-window-width/fourier64_basis_dfg4.json)

Raising nominal amplifier gain to **28 dB** lets the SFG compiler use less weight pump energy. With a **+0.10 dB** margin above the per-matrix calibrated setpoint, this 64 × 64 circuit reached **8.97–9.22 fJ/MAC** across the two stages and both matrix pairs. The remaining settings are 4× conversion, 30 pJ amplifier saturation energy, 200,000 photons per unit tooth and a 0.78 weight pump return coupler. In the first stage on pair 101, 4.68 fJ/MAC goes to the weight pumps, 0.92 to the readout pump and 3.37 to the amplifier.

| Matrix workload | Wall fJ/MAC, stage 1 / 2 | Wall pJ/vector, stage 1 / 2 | Two-stage RMS field error | Minimum sampled gain |
|---|---:|---:|---:|---:|
| [Pair 101, each matrix held for 17 vectors](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain28-photons200000-margin0.1-return0.78-seed101-sat30pj-dfg4.json) | 8.97 / 9.18 | 36.72 / 37.58 | 9.76% | +0.070 dB |
| [Pair 159, each matrix held for 17 vectors](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain28-photons200000-margin0.1-return0.78-seed159-sat30pj-dfg4.json) | 9.18 / 9.22 | 37.61 / 37.78 | 9.44% | +0.041 dB |
| [Pair 101, 17 vectors, archived 1× conversion](../results/multiplier-3h/post-window-width/n64-k8-same17-1x-gain28-photons200000-margin0.1-return0.78-seed101-sat30pj-dfg4.json) | 25.59 / 26.30 | 104.83 / 107.71 | 9.20% | +0.068 dB |
| [Four successive fresh matrix pairs](../results/multiplier-3h/post-window-width/n64-k8-fresh4-4x-gain28-photons200000-margin0.1-return0.78-seed101-sat30pj-dfg4.json) | 22.65 / 23.35 | 92.77 / 95.63 | 8.88% | +0.068 dB |

All rows use dense signed matrices, prepared optical weights, three input streams, and a two-stage cascade. The fresh-matrix test changes the optical weight program at each call. It charges fresh pump energy and omits the external mask-generation and per-matrix calibration costs, as in the resident case. A more compact five-guide option with four SFG branches, 16 visits per branch and one two-pass DFG guide met the same sampled precision and gain targets at 0.9 Gvector/s and **12.01–12.47 fJ/MAC** with resident matrices. [Compact case, pair 101](../results/multiplier-3h/post-window-width/n64-k4-same17-4x-gain25.5-photons140000-margin0.16-return0.82-seed101-sat30pj-900mvec.json) · [Pair 159](../results/multiplier-3h/post-window-width/n64-k4-same17-4x-gain25.5-photons140000-margin0.16-return0.82-seed159-sat30pj-900mvec.json)

### How many visits should one vector make to the DFG guide?

At the 64 × 64 operating point above, the DFG stage translates an already-computed vector onto the native comb. Repeated visits build conversion coherently and leave the denominator at **4,096 useful MACs per vector**. A lossless pump circulating unchanged would add its mixing angle on every visit. At fixed conversion on the first transfer maximum or below, doubling the visits would halve the required pump field and quarter its launch energy. In this circuit the pump loses at least 0.30 dB between visits, both signal bands lose at least 0.25 dB, and the optical gates and extra delay add loss. Lengthening the readout loop also increases how much SFG pump energy the compiler must spend to deliver the correct output amplitude.

| DFG visits per vector | Target idler-to-native power transfer before gates | DFG pump alone, fJ/MAC | Complete modeled MVM, fJ/MAC |
|---:|---:|---:|---:|
| 1 | 65% | 5.83 | 13.67–13.92 |
| 2 | 65% | 2.05 | 9.96–10.21 |
| 3 | 65% | 1.242 | 9.22–9.47 |
| 4 | 65% | 0.919 | 8.97–9.22 |
| 5 | 65% | 0.761 | 8.88–9.14 |
| 6 | 65% | 0.681 | 8.87–9.13 |
| 7 | 65% | 0.654 | 8.92–9.18 |
| 8 | 65% | 0.717 | 9.05–9.31 |
| 12 | 50% | 0.399 | 10.81–11.13 |
| 18 | 34% | 0.266 | 15.89–16.50 |

[Full one-to-eight-visit sweep and per-stage energy breakdown](../results/multiplier-3h/post-window-width/n64-dfg-pass-sweep.json)

The 1–8 visit rows use both matrix pairs, each reused for 17 vectors, the same 28 dB nominal amplifier setting and 4× conversion. The six-visit circuit reached 9.44–9.74% two-stage field RMS error and positive sampled minimum gain on both pairs. The difference from five visits is under 0.01 fJ/MAC per stage at the tested settings. The 12- and 18-visit rows use pair 101 and lower internal transfer targets, with the SFG masks recompiled to compensate. At 18 visits the first stage spends 12.27 fJ/MAC on the SFG weights alone, versus 4.68 fJ/MAC in the four-visit circuit. Even a free readout pump at four visits would leave 8.05–8.31 fJ/MAC for the existing weights and amplifier at unchanged settings. That last figure describes this energy ledger only. [Six visits, pair 101](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain28-photons200000-margin0.1-return0.78-seed101-sat30pj-dfg6.json) · [Six visits, pair 159](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain28-photons200000-margin0.1-return0.78-seed159-sat30pj-dfg6.json) · [Twelve visits](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain28-photons200000-margin0.1-return0.78-seed101-sat30pj-dfg12-eta0.5.json) · [Eighteen visits](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain28-photons200000-margin0.1-return0.78-seed101-sat30pj-dfg18-eta0.34.json)

**Jointly varying conversion and pass count.** Increasing the fraction converted in DFG can save more energy upstream than it costs the DFG pump. With four visits and a 78% pre-gate transfer target, totals fell to 8.57–8.81 fJ/MAC. With five visits and a 75.6% target the estimate was **8.51–8.75 fJ/MAC**, or **34.9–35.9 pJ/vector**. Two-stage field errors were 9.76% and 9.42%, and worst sampled projected stage gain was +0.034 dB. We used the same pair of matrices per seed, 17-vector reuse, hardware, throughput and calibration settings as in the original sweep. The two extra targets were chosen using an approximate energy balance between the SFG pumps and the DFG pump, then tested with the loaded model. These are sampled design points. [Five visits at 75.6%, pair 101](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain28-photons200000-margin0.1-return0.78-seed101-sat30pj-dfg5-eta0.756.json) · [Pair 159](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain28-photons200000-margin0.1-return0.78-seed159-sat30pj-dfg5-eta0.756.json) · [Four visits at 78%, pair 101](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain28-photons200000-margin0.1-return0.78-seed101-sat30pj-dfg4-eta0.78.json) · [Pair 159](../results/multiplier-3h/post-window-width/n64-k8-same17-4x-gain28-photons200000-margin0.1-return0.78-seed159-sat30pj-dfg4-eta0.78.json)

**A thousand visits by one vector.** The frequency-converting interaction exchanges photons between the selected idler and the native field. Both fields experience the same modeled inter-pass loss. With $M$ visits, $M-1$ returns at 0.25 dB each and $2M$ gate traversals at 0.03 dB each already cost about **310 dB** at $M=1000$. Including gate extinction brings this to at least 310.6 dB, before additional routed delay. Even perfect conversion of the surviving photons could recover at most $8.7\times 10^{-32}$ of the original signal photons. Retaining 65% over 999 returns would require total loss below about **0.0019 dB per return**. The existing 40 ps packets, 12 ps settling time and one clearing slot admit up to 18 visits per guide at 1 Gvector/s. Scheduling 1,000 visits would require an issue period of at least 52.05 ns and at least 319.68 ns of internal waiting per vector. Lowering the input rate alone does not recover the lost photons. [Two-field propagation and gate model](../results/multiplier-3h/semantic/sfg/physical_terminal.py) · [Scheduling model](../results/multiplier-3h/semantic/sfg/interleaved_loops.py)


### Reusing the guide for independent vectors

On a new input vector the readout starts with a newly computed idler, so its signal sees only the chosen number of visits. Holding the same matrix allows the weight pumps to be replenished from their stored fields. The readout pump likewise incurs one cold launch followed by a refill on every vector. Reuse of the physical waveguide alone leaves these pump and amplifier charges in place.

For the four-visit circuit with 65% pre-gate transfer, both 64-vector simulations gave **8.38–8.60 fJ/MAC**. Holding their measured amplifier means fixed and amortizing the pump launch over 1,000 vectors predicts **8.15–8.37 fJ/MAC**. Of this, the DFG pump accounts for 0.822 fJ/MAC, compared with 0.919 at 17 vectors. The worst sampled gain in the 64-vector runs fell to −0.045 dB at the original trim. The projection estimates average energy only. [64 vectors, pair 101](../results/multiplier-3h/post-window-width/n64-k8-same64-4x-gain28-photons200000-margin0.1-return0.78-seed101-sat30pj-dfg4.json) · [Pair 159](../results/multiplier-3h/post-window-width/n64-k8-same64-4x-gain28-photons200000-margin0.1-return0.78-seed159-sat30pj-dfg4.json) · [Pump amortization and 1,000-vector projection](../results/multiplier-3h/post-window-width/n64-dfg4-resident1000-projection.json)

A longer direct run on pair 101 processed **250 vectors with four visits each**, giving **1,000 DFG guide traversals per stage per stream**. It used **8.18 and 8.39 fJ/MAC** in the two stages, including 0.827 fJ/MAC for the DFG pump. Two-stage field RMS error was 9.51%, and the weakest projected gain was −0.084 dB at the unchanged trim. [1,000-traversal loaded simulation](../results/multiplier-3h/post-window-width/n64-k8-same250-4x-gain28-photons200000-margin0.1-return0.78-seed101-sat30pj-dfg4.json)

At the five-visit, 75.6% setting, the 64-vector runs used **8.01–8.22 fJ/MAC**. The same cold-launch and refill accounting, using each stage’s 64-vector mean amplifier energy, projects **7.81–8.01 fJ/MAC at 1,000 vectors per fixed matrix**. The 64-vector two-stage field errors were 9.53% and 9.35%. Minimum sampled gains were −0.022 and −0.052 dB with the same trim that cleared the shorter 17-vector tests. No gain or field error is extrapolated to 1,000 inputs. [Five-visit run, pair 101](../results/multiplier-3h/post-window-width/n64-k8-same64-4x-gain28-photons200000-margin0.1-return0.78-seed101-sat30pj-dfg5-eta0.756.json) · [Pair 159](../results/multiplier-3h/post-window-width/n64-k8-same64-4x-gain28-photons200000-margin0.1-return0.78-seed159-sat30pj-dfg5-eta0.756.json) · [1,000-vector projection](../results/multiplier-3h/post-window-width/n64-dfg5-resident1000-projection.json)

### One independent vector per pump round trip

The proposed pump loop holds a phase-referenced DFG readout tone. On cycle $n$, a 25% power tap delivers a working pulse to the DFG guide together with a **new** incoming idler vector. A wavelength demultiplexer sends the native vector output downstream and the residual pump to a return coupler. The remaining 75% of the reservoir pulse takes a bypass with adjustable optical gain. Both pump arms meet at the return coupler with their delays, polarization and carrier phases matched. The circulating pulse is available for vector $n+1$. The upstream SFG bank still supplies the completed idler vector for each readout.

For matched, lossless split and return couplers with power tap $t$, the returned reservoir field before common-path losses is $A_{n+1}=[(1-t)b+t h_n]A_n$. Here $b$ is the complex bypass field transmission including gain, and $h_n$ is the work arm's complex transfer into the original pump mode. Other modes and the unused combiner port are excluded from the recovered energy. As an illustration, $t=0.25$, $b=1$, and 90% work-arm power recovery at zero relative phase give $(0.75+0.25\sqrt{0.9})^2=97.45\%$ power recovery for the whole stored pulse. The gain controller replenishes the net round-trip loss, accounting for the returning work arm. A working pulse of energy $E$ requires $4E$ before the tap.

The bypass reduces the effect of a single vector's work-arm perturbation on the *next stored pump*. Errors already present in the reservoir persist, and amplifier noise adds new ones. Applied to the SFG weights, a simulated 25% tap extended the interval within 5% mask-field error from 15 to 104 independent vectors for one matrix pair. At the archived 0.8 dB return loss, the added pump amplification outweighed the saving from fewer full mask regenerations. The follow-up compares both pump paths separately, measures complete MVM gain and precision, and prices a low-loss version against coherent refill on the same return path. [Tapped-pump energy and mask lifetime](tapped-pump-comparison.md) · [Existing DFG refill circuit](../results/multiplier-3h/semantic/sfg/physical_terminal.py)
