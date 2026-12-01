# Streamed weight combs as the homodyne reference

One broadband balanced receiver can multiply two signed combs and integrate a whole row. The weight light is both the operand and the phase reference. A bank of 128 receivers followed by 128 signed modulators returns a single comb that can drive an identical bank. For dense weights with peak amplitude at most twice their unit-RMS scale, the isolated system projects **7.15 fJ/MAC, or 117.2 pJ/vector**, with **9.19% simulated output-field error**. Correcting the modulator's leading curvature lets a smaller carrier reach **6.30 fJ/MAC at 20% wall-to-flat-comb efficiency, or 9.06 at 10%**, with 9.40% error. Both estimates assume that encoded weight combs are supplied. They include an electrical allowance for their optical carriers. [Energy and field model](../models/comb_overlap.py) · [Photoelectric multiplication, Hamerly et al.](https://doi.org/10.1103/PhysRevX.9.021032)

## Ports and timing

* **Vector.** One waveguide carries 128 teeth on a 25 GHz grid centered near 1550 nm. Coordinate `i` is the signed real amplitude of tooth `i` relative to a phase-locked master. A common, fixed per-tooth phase pattern can reduce the crest factor of typical packets. It cancels in the dot product. Normalize the initial vector to mean square one and each weight row to norm at most one. An arbitrary matrix can use one fixed block scale at load time. Small rows or rescaled inputs then have a worse signal-to-noise ratio.
* **Weights.** Each of 128 row ports carries 128 independently supplied fields, proportional to `sqrt(N) W[j,i]` on the same grid as `x[i]`. This carries all 16,384 coefficients. Use a common master comb and registered phase on each row path. Divide the input among the 128 receivers with a passive splitter. Each receiver mixes its one copy with its row on a 50:50 hybrid feeding two matched photodiodes. There is no data fanout after detection and no extra readout laser.
* **Window.** Integrate difference current over a flat 800 ps window, exactly 20 comb periods. Use 200 ps per 1 ns slot for settling, latching and reset. The source budget pays for CW illumination during that guard. For a normalized gate `g(t)`, the gain from a crossed pair of teeth is the Fourier coefficient of `g` at their difference frequency. The rectangular window has a zero at each nonzero tooth difference. Finite settling, dispersion, relative repetition-rate error, and jitter change the measured matrix. A broadband diode need only collect photocurrent linearly and integrate out optical beat terms. Both peak and average currents must be within its linear range.
* **Return.** Sample the signed difference, apply analog voltage gain, and hold it for the next output slot. Demultiplex a clean master comb, drive one push-pull Mach–Zehnder modulator per line about its field null, and wavelength-multiplex the lines onto one output. A negative voltage gives a negative field. A frequency mux combines *different* teeth, so its insertion loss is charged in the transmitter. There is no additional 1:128 projection at this mux. Use the input's carriers, phase pattern, repetition grid, time window and photons per unit field. The clock/lock rail includes the reference distribution. An upstream source encoding known inputs may precompensate its modulator when setting the specified input field. [Shaped-comb homodyne measurement](https://doi.org/10.1038/s41534-021-00419-w) · [Subvolt push-pull modulator experiment](https://muri2.engr.utexas.edu/sites/default/files/publication/ol-45-5-1112.pdf)

The 1 Gvector/s estimate assumes all row packets are available together. That is 16.384 trillion coefficients/s if the matrix changes every vector. A single row-comb stream at one row/ns can instead serve one receiver in 128 slots, with delayed input replicas and 128 held results. Its throughput is at most 7.81 Mvector/s per engine. At that rate an 8 mW always-on rail alone costs 62.5 fJ/MAC. Any buffering, optical replay, or faster serialization required of the source belongs to that alternative's budget.

## How much light to supply

Let `a` and `b` be detected photons per tooth for unit input amplitude and unit scaled weight amplitude, respectively. For row `w`, an ideal balanced measurement of coherent states gives

```text
D = n_plus − n_minus
E[D] = 2 sqrt(N a b) wᵀx
Var(D) = a ||x||² + N b ||w||² + σe²
```

The last term is the variance in electrons of the complete differential receiver. For unit-norm rows, unit-mean-square inputs and absolute receiver RMS `r` in units of the ideal row RMS, the constraint becomes `4 r² a b = a + b + σe²/N`. This includes shot noise from both finite beams. It follows directly by integrating the squared sum and difference fields and adding the two Poisson variances. The model also evaluates the optical intensities explicitly on every basis vector and checks the resulting matrix including signs.

An input/output port needs `N a/(T_x QE)` photons per unit tooth to cover the fanout. A unit-norm row at the weight port needs `N b/(T_w QE)` photons in total. Define `H_x` as the data carrier's maximum field in unit amplitudes and `H_w` as the maximum field of a weight in units of `1/sqrt(N)`. A flat carrier attenuated by a modulator pays for its full scale even for a zero. For an arbitrarily loaded signed row the model requires `sqrt(N) max_i |w_i| ≤ H_w`. Setting `H_w = sqrt(N)` covers even a unit basis row. Choosing `H_w = 2` is justified for the tested dense matrix. A single high-peak row can exhaust a common carrier range without any connection to matrix rank.

Each data launch costs `a hν H_x²/(η T_tx d T_x QE)` fJ/MAC and the weight carriers cost `b hν H_w²/(η T_tx d T_w QE)`. Here `η` is wall-to-flat-comb efficiency and `d` the integration duty factor. The 1:128 data split is included through the port photon count. With complete data and weight prices `A` and `B` per detected unit photon, minimizing `A a + B b` gives the following finite-source optimum for this topology.

```text
c = 4 r²,   u = σe²/N
a = (1 + sqrt[(B/A)(1+c u)]) / c
b = (1 + sqrt[(A/B)(1+c u)]) / c
```

## Electrical estimate

The design point uses `r = 8%`, `σe = 80` electrons RMS, `H_x = 3.5`, `η = 20%`, `T_tx = 72%`, `d = 80%`, `QE = 85%`, `T_x = 70%` (excess loss on the data route) and `T_w = 80%`. The prices below are design targets. For scale, a measured microcomb delivered 11 mW at 2.8% wall-plug efficiency referenced to its gain section. Equalizing 128 coherent lines over 3.175 THz introduces another requirement. A measured digital Ge/CMOS receiver consumed 690 fJ/bit. The proposed analog receiver's simultaneous energy, noise and linearity need a circuit measurement. [Electrically driven microcomb](https://doi.org/10.1038/s41467-024-48544-2) · [CMOS photonic receiver](https://pubmed.ncbi.nlm.nih.gov/20173840/)

| Electrical rail, fJ per real MAC | Repeated stage, H_w = 3.5 | Isolated MVM, H_w = 3.5 |
|---|---:|---:|
| Fresh coherent carrier delivered to output | 2.158 | 1.788 |
| Carriers for all 128 weight combs | 2.047 | 2.570 |
| Balanced receiver, reset, voltage gain and hold (190 fJ/row) | 1.484 | 1.484 |
| Output modulator drive (70 fJ/row) | 0.547 | 0.547 |
| Shared clocks, bias monitoring and phase locks (8 mW at 1 Gvector/s) | 0.488 | 0.488 |
| Initial data carrier and 70 fJ/coordinate input drive | paid by preceding stage | 2.335 |
| **Total** | **6.724** | **9.213** |
| **pJ per completed vector** | **110.17** | **150.94** |

In a chain, the previous tile supplied the incident data comb. An isolated calculation charges initial vector generation **and** regenerates the full output. Reoptimizing source balance on each boundary gives `a,b = 94.24,102.12` (chain) and `78.08,128.24` (isolated). They are two different settings. For the chain setting, input and output each have a scale of **20,273 photons per tooth at unit amplitude** (0.333 pJ per unit-RMS vector in the window). A unit-norm weight row uses 19,222 photons at its ingress. If a meter starts at both supplied optical ports, it sees 4.678 fJ/MAC inside this stage including output restoration. The 6.724 figure additionally pays the electrical source equivalent for the arriving weight light.

Unknown weights arrive already encoded. If electronics fetch or set them afresh, add their actual energy per coefficient directly in fJ/MAC. At `H_w=3.5` the isolated result leaves **0.787 fJ per new weight** for everything beyond the priced rails. With `H_w=2`, the isolated result is 7.154 fJ/MAC and leaves **2.846 fJ**. Holding external weight settings over `K` vectors divides the *setting* cost by `K`. This architecture still consumes the weight photons on every read. Extra digitization, a digital input source, cooling, or upstream memory traffic needs a separately specified implementation and draws from the same margin. The listed input driver accepts analog settings.

| Change to the 3.5-headroom case | Repeated fJ/MAC | Isolated fJ/MAC |
|---|---:|---:|
| Weight peak bounded by 2 × RMS scale | 5.11 | 7.15 |
| 10% wall-to-flat-comb efficiency | 10.93 | 15.36 |
| 2.8% efficiency | 32.56 | 46.97 |
| 5% receiver RMS with the same output modulator | 12.06 | 17.07 |
| 150 electrons RMS receiver noise | 8.12 | 11.19 |
| 100 Mvector/s with unchanged shared power and duty | 11.12 | 13.61 |
| Weight source sized for any unit row, H_w = √128 | 19.76 | 24.59 |
| Increased data field headroom, H_x = 15 | 30.57 | 52.03 |

![Electrical energy available to set each fresh weight versus efficiency of the unmodulated comb sources; see ledger for assumptions.](weight-setting-allowance.png)

The chart uses the plain output driver. At the dotted 20% source efficiency line, any cost above the relevant curve takes that design over budget. Energy spent generating electrical weights upstream is particularly consequential because one vector uses 16,384 of them.

### Reducing carrier power with a corrected driver

Approximate the inverse-sine voltage with a linear and a cubic term. With `u = y_est/H_x`, set the drive angle to `clip(u + u³/6 + e/H_x, −π/2, π/2)`. This cancels the leading sine compression and preserves unit small-signal field gain. Choose `H_x = 2.6`, `H_w = 2`, allocate **100 fJ per data line driver** for this transfer and **2% RMS** for its residual setting noise `e`. Shrinking the full-scale amplitude saves carrier power on all 128 illuminating lines. The generated weight fields still have to fit the specified weight range.

| Wall-to-flat-comb efficiency | Repeated stage | Isolated MVM |
|---|---:|---:|
| 20% | 4.58 fJ/MAC | 6.30 fJ/MAC |
| 10% | 6.40 fJ/MAC | **9.06 fJ/MAC** |
| 5.6% | 9.26 fJ/MAC | 13.39 fJ/MAC |

The isolated setting needs 69.07 and 154.99 detected photons per unit data and weight tooth, respectively. At 10% efficiency this allows **0.94 fJ per changed weight** beyond the listed rails. The simulated isolated output gives **9.40% RMS** at ideal phase and timing, and 13.51% after two dense stages. A cancelling row gives 0.082 absolute RMS. The aligned positive row saturates at 2.6 against a true 11.31. Linearizing the driver helps typical values while reducing peak range. The extra 30 fJ/driver, its residual nonlinearity and its bandwidth require a circuit measurement. The first data packet is specified at the optical input, with a source/driver allowance for producing that packet in the isolated case.

## Accuracy at the output comb

With an uncompensated, null-biased output modulator the nominal delivered field is `H_x sin(clip(y_est/H_x, −π/2, π/2))`. The Monte Carlo test uses one fixed dense, signed 128 × 128 matrix with independent uniform entries before row normalization, and 4,096 independent signed probes normalized to mean square one. It draws two Poisson counts per row, adds differential electronic noise, and applies the modulator response. No gain is fitted to the answers. For the repeated setting at `H_w=3.5`, the receiver contributes 7.99% RMS, the noiseless modulator alone gives 5.02%, and the combined delivered field has **9.19% normalized RMS error**. A two-layer run, feeding the actual first output to the next receiver, reaches **13.64%**. At a unit-amplitude port an independent ideal quadrature measurement would add about 0.35% RMS at the repeated setting. Its quantum noise is already represented in the next balanced receiver when cascading.

A row of equal positive weights and an alternating-sign input should cancel. The simulation gives 0.081 absolute RMS around zero. The same row and an all-ones input should give `√128 = 11.31`. The driver saturates at **3.50**. This dynamic-range failure occurs on a legal dense program even though the detector's ideal integral is correct. Dimension the field range for the workload or choose a calibrated common matrix scale and reprice its noise floor. No uniform relative accuracy is possible near an exact zero.

At the repeated operating point one unit of output gives about 2,220 differential electrons. A 20 fF integration node converts this to about 18 mV. With a hypothetical 1 V half-wave modulator and `H_x=3.5`, the output circuit needs about 0.18 V per unit, roughly tenfold voltage gain. Two 10 fF resets at 300 K contribute about 57 electrons RMS before other noise. A fractional detection imbalance `δ` leaks `δ N(a+b)` electrons for the normalized operands. Keeping that residual below 2% of unit output requires approximately `|δ| < 0.0018` after calibration. Measure this under varying input norms, a repeated positive row, and nulled rows; also measure the gate transfer, modulator residual chirp and fanout path stability over the full band. For the isolated `H_w=3.5` case, wall-to-flat-comb efficiency must exceed **17.73%** with the other rails held fixed. Those measurements determine whether the modeled margin survives in hardware.

The waveform checks assume the correct differential phase and ideal gate. For a flat gate starting at zero, the cross-tooth coefficient at separation `k` is `exp(iπkΔfT) sinc(kΔfT)`, with normalized sinc. Evaluating this matrix for a gate that runs 1 ps long gives 0.72% RMS complex transfer error over isotropic directions and 4.87% in the worst singular direction. At 0.1 ps these become 0.14% and 1.54%. These are additional errors for that specific perturbation.
