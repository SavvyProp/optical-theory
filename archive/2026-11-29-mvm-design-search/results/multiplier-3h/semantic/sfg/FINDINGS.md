# Traveling-wave SFG MVM search

Deadline snapshot at 2026-11-26T09:10:04+00:00. The campaign began at 06:10:04 UTC on 26 November 2026.

One real scalar multiply and accumulation counts as one MAC. A square N-mode MVM carries N² independent real matrix entries. Seventeen different columns of X invoke the matrix seventeen times and count 17N². A second independently programmed matrix validates the physical native comb handoff. Complex weights and both optical quadratures were tested separately.

## Energy under matched operating conditions

The table uses the same 1 Gvector/s native data interface, 25 GHz carrier pitch, 40 ps frame, 0.03 dB/cm incremental delay loss and 0.03 dB per access gate. The hard frequency span is 6.5 THz. Both actual pump reservoirs and a 10 pJ saturation-energy output amplifier are simulated. The amplifier includes gain recovery and 3.01 dB noise figure. These are component sensitivity assumptions. The energy unit is wall fJ per useful matrix MAC.

| Width | Nonlinear guides per MVM | Active pump frequencies | Slope | W sequence | Independent matrix seeds | Optical energy per stage | Native two-stage RMS | Worst held-out projected gain |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 48 | 3 | 190 | 1× | 17 columns per W | 3 | 33.62–35.08 | 8.1–8.6% | -0.14 dB |
| 48 | 3 | 190 | 4× | 17 columns per W | 3 | 10.19–10.47 | 8.7–9.2% | -0.17 dB |
| 72 | 7 | 143 | 1× | 17 columns per W | 3 | 30.39–31.19 | 9.1–9.5% | -0.22 dB |
| 72 | 7 | 143 | 4× | 17 columns per W | 3 | 9.29–9.57 | 9.5–10.0% | -0.24 dB |
| 32 | 3 | 126 | 1× | New W every column | 2 | 123.16–123.89 | 8.3–8.6% | -0.06 dB |
| 32 | 3 | 126 | 4× | New W every column | 2 | 33.11–33.46 | 8.6–8.9% | -0.10 dB |
| 48 | 3 | 190 | 1× | New W every column | 2 | 88.43–89.62 | 8.3% | -0.11 dB |
| 48 | 3 | 190 | 4× | New W every column | 2 | 23.83–24.08 | 8.7–8.8% | -0.15 dB |

The stage prices include optical pump creation and replenishment at 25% wall efficiency and incremental emitted amplifier power at 12.1%. They exclude electrical shaper updates, switch clocks, phase locks, amplifier standby power and per-matrix calibration. The 4× cases use four times the archived conversion slope of 0.008/pJ. With already prepared weight light, fresh W requires a new encoded pump on every vector. In the fresh-W simulations the fixed terminal pump survives across different W. [Complete waveform implementation](integrated_native.py) · [Repeated W](integrated-native-panel.jsonl) · [Independent fresh W](integrated-fresh-panel.jsonl)

The N48 design has two SFG waveguides and one native DFG waveguide, 24 SFG reads per matrix-vector product and eight DFG reads. It performs 96 independent MACs per SFG transit and sustains 768 G useful MAC/s per installed nonlinear guide in the ideal synchronized schedule. Separate add and drop gates divide a 1 ns period into 14 core slots and 17 terminal slots, with full-loop delays of 357.14 and 352.94 ps. This scheduling uses multiple packets in flight inside a traveling-wave guide. [Calendar and finite switching fields](041-clearing-slots-for-shorter-interleaved-loops.json)

## Integrated candidate selection

The adaptive search first varies geometry, port brightness, gain, terminal depth and source budgets. A second search selects promising interleaved candidates, runs the joint physical pump and amplifier model on new matrices and changes gain margin and feedback strength using prior held-out measurements. The measured gain is relative to the intended W applied to the actual arriving field. The margin trials use distinct held-out seeds for sequential decisions. [Adaptive drive search](live_interleaved_search.py) · [Adaptive integrated search](live_integrated_search.py) · [Gain margin adaptation](integrated_margin.py)

The lowest sampled maximum of the two stage prices at 1× was **34.21 fJ/MAC** for a 48-wide scalar-polarization design with 3 nonlinear guides per stage, 190 addressed frequencies, 100,000 photons/tooth and nominal +25 dB restoration. Its two-stage RMS was 9.57% and its worst sampled gain was +0.059 dB. This is one selected seed (3333) tested on 51 column samples, with W reused for seventeen calls. The fresh-W rail counterfactual under the same two program energies is 85.48–87.65 fJ/MAC. [Adaptive results](integrated-adaptive.jsonl) · [Fixed margin trials](integrated-margin-panel.jsonl) · [Polarization trials](integrated-polar-panel.jsonl)

The lowest sampled maximum of the two stage prices at 4× was **9.50 fJ/MAC** for a 48-wide polarization-resolved design with 3 nonlinear guides per stage, 95 addressed frequencies, 100,000 photons/tooth and nominal +25 dB restoration. Its two-stage RMS was 9.94% and its worst sampled gain was +0.023 dB. This is one selected seed (159) tested on 51 column samples, with W reused for seventeen calls. The fresh-W rail counterfactual under the same two program energies is 22.02–22.61 fJ/MAC. [Adaptive results](integrated-adaptive.jsonl) · [Fixed margin trials](integrated-margin-panel.jsonl) · [Polarization trials](integrated-polar-panel.jsonl)

Repeated probes on dense matrices answer a different question from arbitrary worst-case precision. At N48 the nominal +25 dB local Jacobian of an orthogonal W had worst in-phase field gain 0.833 near an all-ones comb. For one ill-conditioned dense W the same all-mode metric was −1.172, or 0.785 after restricting the calculation to intended singular gains greater than 10% of the largest. Strongly row-correlated full-rank matrices gave 63.9% pair RMS in one integrated N48 run. [Directional gain](044-worst-direction-native-field-gain.json) · [Eight-stage cascade](030-loaded-gain-percentile-checkpoints.json) · [Integrated stress](integrated-native-panel.jsonl)

## What the source-tooth count measures

Each N48 pump burst addresses 190 optical carriers spread across 5.95 THz. Twelve different weighted bursts per guide repeat on a 1 ns schedule. At 1 GHz spectral resolution each of two simulated pump banks needed approximately 1,600 harmonics to hold 90% of its energy. Selecting the 516 highest-energy resolved harmonics retained approximately 56%. The resulting two-stage error was 83%, or 77% after refitting those line amplitudes over the useful windows. Nearly all power remains inside 6.5 THz. A 516-tooth ceiling applied to every resolved static harmonic rules out this candidate; a ceiling on addressed simultaneous carrier channels permits its time-modulated source. The energy of the programmable source remains to be established. [Spectral audit](046-resolved-spectrum-versus-addressed-carrier-budget.json)

The directly optimized stationary-pump alternative preserves arbitrary native data pitch in its model. Its N24 eight-guide example used 516 static amplitudes per guide at 2 GHz minimum separation and cost 64.06 repeated /239.84 fresh fJ/MAC at 10.16% two-stage RMS. Nearly native-pitch stationary pumps had poor expressivity or very high optical cost in this tested family. [Direct stationary operator fit](048-direct-static-comb-operator-fit.json)

## Weight reuse and source preparation

Each weight reservoir earns credit according to the physical overlap of the returned waveform and the desired next pump. At N48 an independently changed W required around 99.5% of cold W source energy. Unchanged or sign-flipped W required around 21.7%, with rank-one updates in between. For a single stage, calibrating the mean returned field on 24 other vectors and replacing more residual light improved precision at added energy. The independent monochromatic DFG controls can persist across unrelated W and acquire a small photon contribution from downconversion. [Differential refill](028-version-aware-coherent-pump-displacement.json) · [Physical dual returns](043-joint-depleted-weight-and-native-terminal-returns.json)

An input consisting of unprocessed native W columns needs frequency translation and a temporal Fourier network before it can supply ordinary-diagonal masks. In one N48 test, a source already placing the raw columns on staggered pump carriers cost 27.16 fresh /10.42 shared fJ/MAC and had 19.3% pair RMS with a static raw-W control. Translating unshifted columns raised the same case to 738.69/196.58. The strong per-W inverse used by the better integrated models assumes externally prepared complex masks. [Raw optical W loader](042-raw-optical-weight-column-loader.json) · [IQ control precision](038-finite-iq-pumps-with-discrete-nullspace-correction.json)

## Evidence count

The stream recorded 5,093 packed-core proposals, 308 native-assembly proposals, 555 replicated-rate evaluations, 658 traveling-wave pipeline evaluations and 64 adaptive integrated forward evaluations with completed rails. These include related mutations and failed physical gates. The numbered records contain the distinct architectural hypotheses. [Packed raw trials](packed-adaptive.jsonl) · [Native assembly trials](native-adaptive.jsonl) · [Rate trials](rate-adaptive.jsonl) · [Pipeline trials](interleaved-adaptive.jsonl) · [Integrated trials](integrated-adaptive.jsonl)

## Precision, polarization and stored-pump implementations

The same optical energy can have different errors when the allowable input ensemble, W correlation, gain headroom or photon level changes. A precision search independently adjusts signal brightness, optical gain, effective nonlinear coupling and repeated coherent copies. The table uses the least shared energy among sampled N48 cases meeting each stated paired error. The finite-copy search uses ideal gain restoration and modeled pump retention. For copies greater than one, throughput is a duty lower bound pending a complete multi-copy calendar. [Precision model and search](precision_frontier.py) · [Raw precision trials](precision-frontier.jsonl)

| Paired field RMS target | Lowest sampled N48 shared fJ/MAC | Fresh-W fJ/MAC | Photons/tooth | Signal copies | Compute guides needed at 1 GHz, duty lower bound including terminal |
|---:|---:|---:|---:|---:|---:|
| 10% | 9.09 | 15.32 | 200,000 | 1 | 4 |
| 7% | 15.48 | 51.40 | 100,000 | 1 | 3 |
| 5% | 40.59 | 114.95 | 400,000 | 2 | 4 |
| 3% | 64.57 | 139.83 | 800,000 | 4 | 7 |
| 2% | No sampled passing N48 point | | | | |

The polarization-resolved N48 design uses 95 physical carrier frequencies across 2.35 THz and 190 independently controlled polarization-frequency values. With equal tensor strengths and +0.18 dB margin, seed159 gave 9.30 and 9.50 fJ/MAC in the two physical stages at 9.94% pair RMS and a +0.023 dB minimum projected gain. Seed101 gave 10.97% pair RMS and a negative stage-two minimum under the same settings. Reducing the weak coupling amplitude to 0.65 raised the seed159 prices to 12.47 and 12.81 fJ/MAC. [Integrated polarization test](integrated-polar-panel.jsonl)

The trace below shows one of the two scalar-polarization N48 pump banks. Orange lines in the middle panel mark the 25 GHz carrier grid. The finer structure comes from the 1 ns mask train. [Regenerate the plot](plot_pump_spectrum.py)

![Pump power over time, resolved modulation lines, and cumulative optical power versus retained lines](pump-spectrum.png)

A self-amplified weight memory can replace externally shaped per-column refill with a broadband scalar optical gain. The first N48 fixed-gain test costs 9.42 fJ/MAC across the more expensive stage, with 12.7% paired RMS. Its mean stored W field error is 4.9%. Periodic full reloads, local pump saturation, phase error and sensing are tested separately. [Active optical W memory](autonomous-pump-loop-panel.jsonl)

The amplifier's initial inversion is another independent energy boundary. For one finite run of seventeen calls at N48, starting the 10 pJ saturation-energy device from zero inversion would add 12.36 fJ/MAC to its first stage. A physically operating amplifier can carry this stored energy across matrix changes. Scalar metering tests measure preamp energy with a tap and include feedback-delay loss and actual inversion recovery. [Scalar gain and startup ledger](scalar-gain-control-panel.jsonl)

## Native I/Q convention and batched columns

For a genuinely complex W acting on complex inputs, each tooth carries both components of one complex column. The N48 seed101 integrated run with 4× slope and standard calibration gave 9.29% complex pair RMS at 10.44 and 10.14 fJ per complex coefficient accumulation. It receives no fourfold real-MAC credit. [Complex matrix and inputs](055-native-complex-matrix-and-complex-column-stream.json)

For a real W, two independent real columns can instead enter as one native packet (x₁+i x₂)/√2. Its output is in exactly the same paired encoding. Seventeen such real columns take nine optical packets, including a single last column. At N48 seed101 this costs 5.99/5.93 fJ per real MAC at 9.7% decoded-column RMS under a tuned 2 ns, 0.8 dB return. Two shorter trips with 1.6 dB total return cost 7.15/7.07. The scalar baseline used all seventeen packets, giving 10.30/10.27 fJ and 7.54% real-axis RMS. This saving requires the same real W for both columns and already-paired optical ports. [Actual finite-column comparison](056-two-real-columns-per-native-iq-packet.json)

Alternatively, balanced coherent couplers can accept and release two separate signed real combs. For this physically separate-port contract, send both conjugate rails through the same core and recombine them optically. In the zero-additional-loss N48 control, the two stages used 10.28–10.33 fJ/real MAC with 9.84% complex-output RMS. The paired-I/Q throughput credit is absent under this implementation. [Two-rail physical-port check](native-twin-rails-panel.jsonl)
