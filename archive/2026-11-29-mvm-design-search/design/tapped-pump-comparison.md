# Does a tapped pump reservoir save energy?

The implementation follow-up draws the complete 64 × 64 Fourier MVM multiplier and tests longer input sequences with two interleaved DFG read-tone packets, explicit branch phase registers and a footprint budget. [Optical layout and updated estimates](fourier-mvm-64.md)

A 25% power tap preserves a programmed weight comb through more independent inputs. At the archived 0.8 dB pump-return loss it also increases electrical energy per MAC. The weights give the clearest reason to consider the design. The fixed DFG tone carries no matrix information and changes very little during readout.

## Circuit and energy balance

The simulated native 64 × 64 MVM has eight SFG guides and one DFG guide. Each SFG branch uses eight distinct 127-tooth weight packets per vector. The same 64 masks serve the next independent vector when the matrix stays fixed. The DFG guide makes one encounter with each newly computed vector in the matched comparison. It restores the signal to the input comb's wavelength grid. Each completed vector earns 4,096 real MACs. The signal amplifier, gates, conversion target, accepted optical bands and 1 Gvector/s issue rate are shared across the comparison.

For a working pulse of optical energy $E$ and power tap $t$, the reservoir holds $E/t$. The work arm returns the complex amplitude fraction $h$ in the reusable optical mode. The bypass amplifier has field gain $b$, and the shared passive return has power transmission $C$. With an ideal splitter and matched recombiner, the next stored field is $\sqrt C[(1-t)b+t h]A$. For aligned arms, at the calibrated mean $h$, restoring the field requires

$$
b=\frac{1/\sqrt C-t h}{1-t}, \qquad
E_{\rm wall,amp}=\frac{(1-t)E}{t\eta_a}\max(0,|b|^2-1).
$$

The model charges the first reservoir fill at $E/(t\eta_s)$ and each intervening amplifier top-up at its incremental electrical cost. Over $K$ reads from a seed, the mean is $[E/(t\eta_s)+(K-1)E_{\rm wall,amp}]/K$ for constant return. The propagated calculation uses the actual vector-dependent fields and includes amplified spontaneous emission. Loss that affects only the working arm belongs in $h$. Loss on the reservoir path affects all the stored energy.

At $t=0.25$, $C=10^{-0.8/10}$, $h=1$, source efficiency $\eta_s=25\%$ and amplifier efficiency $\eta_a=20\%$, each subsequent top-up costs **4.11 $E$**. Launching a fresh working pulse costs **4.00 $E$**. The incumbent coherent refill recovers and uses the surviving pump as well. Its one-pass DFG needs about **4.52 fJ/MAC** for steady refill. The tapped DFG needs **27.56 fJ/MAC** for steady gain alone. Its working tone contains 27.48 pJ, its reservoir holds 109.92 pJ, and each cold start costs 439.7 pJ electrical. The loaded DFG returns about 0.0045 pJ of additional pump light per vector at this operating point. [Energy balance and sensitivity](../results/multiplier-3h/post-window-width/tap_break_even.py) · [Loaded readout ledger](../results/multiplier-3h/post-window-width/tap-readout-n64-same17-seed101-tap0.25-loss0.8-work1-eff0.2-refresh0-eta0.65.json)

## Matched complete-MVM measurements in simulation

The table uses one fixed pair of dense signed matrices (seed 101), 17 independent vectors per stream, three stream realizations and two successive optical MVMs. The energy is electrical fJ per useful real MAC for each stage separately. Field error is the relative RMS of the two-stage output. Gain is the weakest sampled projected single-stage gain over both stages. The matched circuit uses one DFG encounter, 65% target transfer, 4× the archive's reference conversion coefficient and a +0.10 dB output gain trim. The coherent weight refill uses its archived 0.78 field coupler.

| Pump returns | Common loss per return | Stage 1 / 2, fJ/MAC | Two-stage field error | Minimum gain |
|---|---:|---:|---:|---:|
| [Coherent refill on both](../results/multiplier-3h/post-window-width/tap-system-coherent-loss0.8-seed101-n17-coupler0.78-margin0.1.json) | 0.8 dB | 13.67 / 13.87 | 9.76% | +0.069 dB |
| [Tap SFG weight masks only](../results/multiplier-3h/post-window-width/tapped-weight-seed101-n17-t0.25-loss0.8-eff0.2-reset0-skew0-ase1-dfg1-eta0.65.json) | 0.8 dB | 29.82 / 30.61 | 9.60% | +0.057 dB |
| [Tap DFG readout tone only](../results/multiplier-3h/post-window-width/tap-readout-n64-same17-seed101-tap0.25-loss0.8-work1-eff0.2-refresh0-eta0.65.json) | 0.8 dB | 40.08 / 40.28 | 9.76% | +0.069 dB |
| [Tap both the SFG weights and DFG tone](../results/multiplier-3h/post-window-width/tap-system-tapped-loss0.8-seed101-n17-coupler0.78-margin0.1.json) | 0.8 dB | 56.24 / 57.03 | 9.60% | +0.056 dB |
| [Coherent refill on both](../results/multiplier-3h/post-window-width/tap-system-coherent-loss0.1-seed101-n17-coupler0.78-margin0.1.json) | 0.1 dB | 8.72 / 8.88 | 9.86% | +0.067 dB |
| [Tap both the SFG weights and DFG tone](../results/multiplier-3h/post-window-width/tap-system-tapped-loss0.1-seed101-n17-coupler0.78-margin0.1.json) | 0.1 dB | 18.63 / 18.88 | 9.60% | +0.052 dB |

The energy comparison assumes prepared optical weights. In coherent-refill operation, each returning mask is combined with a weaker, phase-locked programmed waveform. Its optical launch energy is included. A repeated electronic rewrite, shaper insertion loss beyond the assumed source efficiency, calibration, amplifier standby and stabilization power would need separate measurements. The tap uses a one-time per-mask calibration and then applies scalar gain. The simulation assumes unsaturated broadband pump gain, ideal tap couplers, matched arms, ideal filtering and quantum-limited noise in the retained modes. It adds pump amplification and return routing to the existing nine nonlinear guides. These energy estimates are conditional on device performance.

## How many multiplications before the weights need regeneration?

![Mask field error across independent reads and complete MVM energy by pump circuit](tapped-pump-comparison.svg)

The lifetime test starts both circuits with the correct 64 masks. One sends 25% of the reservoir power to each SFG encounter. The other sends 100% and restores the residual with direct amplification. Both receive the same working pulse energy at the first encounter, filter the same 127 weight modes and see the same 0.8 dB return loss. Neither receives a new programmed field during the test. As an engineering diagnostic, define a good read as one for which the weight-field RMS error, aggregated over the bank, stays within 5% in **both** stages. The threshold applies to the stored field. The complete two-stage MVM error and weakest gain are measured independently.

* **100% through the guide.** Stage 2 first crossed 5% on read 16, allowing **15 consecutive reads, or 61,440 MACs per resident matrix**. The mask errors at read 64 were 10.60% and 13.12%. [Directly amplified return](../results/multiplier-3h/post-window-width/tapped-weight-seed101-n64-t1-loss0.8-eff0.2-reset0-skew0-ase1-dfg1-eta0.65.json)
* **25% through the guide.** Stage 2 first crossed 5% on read 105, allowing **104 consecutive reads, or 425,984 MACs per resident matrix**. Stage 1 remained within 5% through read 128. At read 64 both were below 3.5%. The two-stage MVM over the last 32 vectors of the 128-vector run had 10.78% group RMS error, and the weakest sampled gain over the full run was −0.248 dB at the original trim. [Tapped return over 128 vectors](../results/multiplier-3h/post-window-width/tapped-weight-seed101-n128-t0.25-loss0.8-eff0.2-reset0-skew0-ase1-dfg1-eta0.65.json)

For these threshold-defined intervals, the tapped design's **cold optical fill per accepted read fell by about 42%**. Its cost relative to direct amplification is $(4/104)/(1/15)=0.577$. The electrical energy to keep the reservoirs full on every read reverses that saving. A 3 fs uncompensated differential delay also moved the first 5% crossing to read 18 in the tapped circuit. Projected gain, MVM error or optical phase stability can limit the usable interval before the mask threshold does. [Timing, ASE, reset and work-arm sensitivities](../results/multiplier-3h/post-window-width/tapped-weight-comparison.json)

## Where a weight-only implementation could pay

**Shared path loss.** For the five-pass DFG design with only the SFG weight returns replaced, an idealized energy balance gives a loss ceiling of about **0.14 dB per return at 64 reads per matrix**, against the original 0.8 dB coherent weight circuit at the same batch length. The limit approaches **0.18 dB at 1,000 reads** if reseeding never becomes necessary. These are ceilings assuming perfect work-mode recovery. Any lower-loss return available to coherent refill also improves the reference design. For a device perspective, Chauhan et al. inferred 0.02 dB/cm propagation loss at 802 nm. At an illustrative group index of 2.2, a 1 ns delay is 13.6 cm, or 0.27 dB at that loss density before any couplers or gain interfaces. The assembled 860 nm pump loop needs its own loss measurement. [Break-even equations and inputs](../results/multiplier-3h/post-window-width/tap_break_even.py) · [Chauhan et al., Optics Express](https://doi.org/10.1364/OE.448938)

**Cost of supplying the coherent refill waveform.** In a 64-vector, one-pass DFG comparison at 0.8 dB, coherent refill with its SFG coupler set per mask used 11.50–11.60 fJ/MAC. The tapped weights used 26.76–27.38 fJ/MAC at similar two-stage error (9.80% and 9.58%, respectively). Both had a weakest sampled gain near −0.05 dB at this trim. Their weight-energy difference amounts to **63–65 pJ per full vector**. A tapped implementation would need to avoid that much additional shaper or reference-source energy per vector, net of its own additional electronics, to win at that loss. If a static shaper is programmed once per matrix, only its incremental optical loss or ongoing power enters this comparison. [Coherent control](../results/multiplier-3h/post-window-width/tapped-weight-coherent-seed101-n64-loss0.8-skew0-dfg1-eta0.65.json) · [Tapped weights](../results/multiplier-3h/post-window-width/tapped-weight-seed101-n64-t0.25-loss0.8-eff0.2-reset0-skew0-ase1-dfg1-eta0.65.json)

**The readout tone.** Even at a hypothetical 0.05 dB common loss on the DFG path, holding the other hardware fixed, the model for 64 vectors gave 10.55–10.68 fJ/MAC for the 25% tap and 8.08–8.22 for the same-loss one-pass coherent refill (pair 101). The matrix may change independently of this fixed tone. The matrix-reload savings therefore belong to the SFG weights. [Loaded readout sweeps, matched controls and energy projections](../results/multiplier-3h/post-window-width/tap-readout-summary.json)

## Low-loss SFG weight storage with the five-pass DFG readout

The most promising use of the tap preserves the existing five-encounter, 75.6%-transfer DFG and only replaces the SFG weight storage. The DFG maintains its 0.8 dB between-vector return in all rows below. Each new input enters at the same 1 Gvector/s issue rate. Each matrix serves **64 independent vectors**, for **262,144 useful MACs per matrix per stream**. The ranges span both stages and two dense matrix pairs. Every row met 10% aggregate two-stage field RMS and nonnegative sampled stage gain on both pairs. Margins of 0.09–0.19 dB above the calibrated gain were selected using the simulation results. The smallest observed positive gain is a sample statistic with little device margin.

| Weight loop | SFG return loss | Electrical fJ/MAC | Two-stage field RMS | Weakest gain |
|---|---:|---:|---:|---:|
| Archived coherent refill, coupler 0.78 | 0.8 dB | 8.01–8.29 | 9.84–9.86% | +0.031 dB |
| 25% work tap, one fill per matrix | 0.1 dB | **7.32–7.55** | 9.77–9.82% | +0.003 dB |
| Coherent refill, coupler 0.78 | 0.1 dB | 6.81–7.06 | 9.92–9.95% | +0.022 dB |
| Coherent refill, coupler tuned to 0.82 or 0.83 | 0.1 dB | **6.38–6.59** | 9.95–9.99% | +0.005 dB |

For the 0.78 controls the two amplifier margins are identical to those of the tapped bank on the same pair. The last row tunes both the coherent return coupling and the two stage margins. It buys less refill energy at the cost of somewhat higher output error. The 25% tap would have to save **3.64–4.14 pJ per full vector** in additional waveform generation or delivery to match this tuned reference, net of pump-amplifier standby, locking and control. At 1 Gvector/s this corresponds to 3.64–4.14 mW per MVM stage. The comparison is sensitive to imperfect work-arm recovery. Applying 90% work-arm power recovery in the scalar 64-read balance adds about 2 fJ/MAC to the SFG tap at 0.1 dB common loss. Both the shared-path loss and complex work-arm return should be measured with real masks and independent inputs. [Tapped pair 101](../results/multiplier-3h/post-window-width/tap-system-weights-loss0.1-seed101-n64-coupler0.78-margin0.1-0.16-dfg5-eta0.756-readoutloss0.8.json) · [Tapped pair 159](../results/multiplier-3h/post-window-width/tap-system-weights-loss0.1-seed159-n64-coupler0.78-margin0.1-0.19-dfg5-eta0.756-readoutloss0.8.json) · [Tuned coherent pair 101](../results/multiplier-3h/post-window-width/tap-system-coherent-loss0.1-seed101-n64-coupler0.82-margin0.09-0.15-dfg5-eta0.756-readoutloss0.8.json) · [Tuned coherent pair 159](../results/multiplier-3h/post-window-width/tap-system-coherent-loss0.1-seed159-n64-coupler0.83-margin0.09-0.19-dfg5-eta0.756-readoutloss0.8.json)

**Tap fraction and refresh interval.** Testing larger working fractions reduced the cost of the circulating inventory. On pair 101, a 50% tap with a full reseed every 24 vectors reached 6.90–7.02 fJ/MAC and +0.0015 dB minimum gain, with 10.17% output error. A 65% tap reseeded every 16 vectors reached 6.75–6.86 fJ/MAC and +0.010 dB, with 10.29% error. Those points may suit a looser precision target. The examples establish a tradeoff between fidelity, refill energy and seed frequency. The best tap fraction depends on the required precision and the actual electrical cost of a mask rewrite. [50% tap](../results/multiplier-3h/post-window-width/tap-system-weights-loss0.1-seed101-n64-coupler0.78-margin0.1-0.19-dfg5-eta0.756-readoutloss0.8-wt0.5-reset24.json) · [65% tap](../results/multiplier-3h/post-window-width/tap-system-weights-loss0.1-seed101-n64-coupler0.78-margin0.12-0.17-dfg5-eta0.756-readoutloss0.8-wt0.65-reset16.json)

To reproduce the tapped result for the first pair, run the following from the post-window-width results directory with NumPy and SciPy available. The readout and weight unit comparisons have separate runners. [Matched system runner](../results/multiplier-3h/post-window-width/tap_system_comparison.py) · [Weight-bank model](../results/multiplier-3h/post-window-width/tapped_weight_bank.py) · [Readout model](../results/multiplier-3h/post-window-width/tapped_readout.py)

~~~sh
OPENBLAS_NUM_THREADS=1 python tap_system_comparison.py weights .1 101 64 \
    --visits 5 --target .756 --readout-loss-db .8 --stage-margins .10 .16
~~~
