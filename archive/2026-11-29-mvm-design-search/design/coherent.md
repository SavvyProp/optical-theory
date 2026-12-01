# Direct optical output with a shared comb amplifier

A separate pumped waveguide for each row can generate its answer at the *final* telecom frequency. A wavelength multiplexer places the 128 answers on one bus and one broadband amplifier restores their field scale. The modeled operating point is **9.25 fJ/MAC or 151.5 pJ per 128 × 128 vector** at one billion independent vectors per second. It requires simultaneous 128-bin mode selectivity, nonlinear coupling above **8.45 pJ⁻¹**, and sufficiently linear broadband output gain. The cited component measurements do not establish this combination. [Reproducible model](../models/coherent_system.py)

## Optical path

1. Send one comb with data frequencies `f_i = f₀ + iΔf` to a passive 1-to-128 splitter. A real coordinate `x_i` occupies the in-phase quadrature with coherent amplitude `√m x_i`. Use 50 GHz pitch, a data-band center near 1540 nm and a common pulse envelope. The 128 native teeth span 6.35 THz. Nyquist-scale pulses have about a 20 ps main lobe. Allow guard time inside the 1 ns frame for the actual filters and their impulse responses. Input and output ports require the same measured spectral-temporal mode, polarization and phase convention.
2. In row guide `j`, launch an independent optical pump comb near 770 nm. Tone `f_i + f_j` carries the sign and magnitude of `w_ji`. Parametric down-conversion creates an idler at `(f_i + f_j) − f_i = f_j`; the seeded signal contributes its complex conjugate. Use distinct signal and idler polarizations or spatial modes at these overlapping wavelengths, including at `i = j`. Lock pump phases to the doubled data-comb reference. The sign at the output then follows the signed-real inner product.
3. Engineer a single accepted idler mode *inside* each interaction, for instance by polarization-selective phase matching and dispersion engineering with row-specific poling. The desired joint coupling has one idler row and a freely shaped signal spectrum. Other pump–signal pairs also satisfy frequency conservation. Their idlers can deplete the pumps and remix into the selected mode before the output filter. The measured bright-field transfer has to include these paths. Demonstrated 64-bin mode-selective **up**conversion and five-output pulse gates provide relevant mode-control precedents. [De et al.](https://doi.org/10.1103/PhysRevResearch.6.L022040) · [Serino et al.](https://doi.org/10.1103/PRXQuantum.4.020306)
4. Separate the idler polarization from the residual input, reject the pump, rotate to the input polarization and use a wavelength multiplexer to place tooth `j` on the output bus. Each row has a different output frequency, so a wavelength-selective combiner avoids a second 1/128 power division. A single phase-preserving amplifier supplies the remaining gain. Net gain, noise and output saturation are specified at the consumer port. The pulse train, carrier grid, sign and field per unit coordinate can then drive the same input splitter.

The weight bus carries 128 row spectra on 128 spatial ports per vector. Across the array the weight frequency indices range from 0 to 254, plus one guard index for padding. Independent ports remove the anti-diagonal collisions of a single convolution. For arbitrary real matrices, specify a known global scale that makes every row norm at most one. The source fills one auxiliary pump tone per row with `√(1 − ‖w_j‖²)`; the corresponding signal input is vacuum. This holds the pump norm and the row gain fixed, including for short rows and zeros. A unit-norm row uses no padding energy. A general scale is a layer encoding parameter and must be propagated to the consumer. Unframed raw row pulses of unknown norm would require a norm measurement and gain correction. No such decoder is priced here.

## Gain, noise and energy

For one normalized padded row `u_j`, the ideal idler field before the mux obeys `b' = cosh(r)b_vac + sinh(r)a_u†`, with `a_u` the selected input mode. Write `g = sinh²(r)` for idler photon gain, `T_i` for splitter excess transmission, `T_o` for row-to-amplifier transmission and `A` for net shared amplifier power gain. Then `⟨b_out,j⟩ = √(A T_o g T_i/N) √m (Wx)_j` for real data. **Set `g = N/(A T_i T_o)`** to deliver the same field per unit input and output. Assume `T_i = T_o = 0.8`. With 20 dB shared gain, each row needs `g = 2`, `r = 1.1462`. Supplying the whole gain in each row would require `g = 200`, `r = 3.3436`. [Parametric amplifier quantum transformation](https://doi.org/10.1103/PhysRevD.26.1817)

For a coherent input and an unseeded idler, the excess photon number per output mode is `n_ex = A T_o g + n_sp(A−1)`. The first term comes from spontaneous down-conversion in each row. Set the inversion factor `n_sp = 1.58` for an illustrative shared amplifier with about 5 dB high-gain noise figure. Each real output quadrature has variance `(1 + 2n_ex)/4`. For isotropic signed data with `E[x_i²] = 1` and unit rows, choosing `m = (1 + 2n_ex)/(4 × 0.07²) = 32,339` gives 7% stochastic quadrature RMS. This is a one-layer ensemble metric. Weak rows and near-nulls have the same additive floor. Scoring both complex quadratures requires accounting for noise in both.

| Electrical rail or load | Assumed operating point | fJ/MAC |
| --- | --- | ---: |
| 128 fresh row pump combs | `r²/E = 10 pJ⁻¹`, 0.1314 pJ per guide, 25% net wall-to-shaped-port efficiency | 4.106 |
| Data comb | 0.534 pJ total launched, 40% net wall-to-shaped-port efficiency | 0.081 |
| Shared amplifier | 50 mW total wall allocation at operating load and 1 Gvector/s | 3.052 |
| Locking, thermal control and timing | 10 mW total at the same utilization | 0.610 |
| Upstream data drivers | 50 fJ per coordinate, including drive electronics | 0.391 |
| Upstream weight preparation | Aspirational **1 fJ per coefficient** including control, padding computation and drive, 129 settings per row and a fresh setting every vector | 1.008 |
| **Total** | **151.5 pJ/vector** | **9.248** |

The guides receive 16.82 pJ of shaped weight light per vector. The consumer receives 0.534 pJ of coherent output on average, plus noise. When both optical operands have already been prepared, the incremental hardware draw is 3.662 fJ/MAC for the shared amplifier and controls. Charging the light sources as well gives 7.849 fJ/MAC. The full table additionally charges electronic data and weight preparation. Matrix reuse divides only the weight-setting line by its reuse count. Output amplification, pump replenishment, losses and all 16,384 useful MACs are already included on each read. For an existing optical producer, count its launch energy once at the interface. [Calculator](../models/coherent_system.py)

The useful coupling `r²/E` refers to the actual 128-bin pump and input envelope at the facets. Ledezma et al. measured 30 dB *degenerate phase-sensitive* small-signal gain with a 1.2 pJ, 75 fs pump and a 35 fs signal near 2090 nm. Converting that value via `G = exp(2r)` gives 9.94 pJ⁻¹ for their different experiment. Pulse length, spectral phase, nondegenerate gain, saturation, poling and bandwidth all change this coefficient. At **1 pJ⁻¹** this system would spend **46.2 fJ/MAC**. The archive's 0.008/pJ weak-SFG slope concerns a different interaction and output wavelength. [Ledezma et al., Fig. 2](https://doi.org/10.1364/OPTICA.442332) · [64-bin SFG measurement](https://journals.aps.org/prresearch/supplemental/10.1103/PhysRevResearch.6.L022040/Frequency_bin_unitaries_supplement.pdf)

There is **12.3 pJ/vector** of margin under 163.84 pJ. Varying one parameter at a time gives three break-even tests. The pumped row must reach `g = 2` below **0.1555 pJ** at 25% delivery. The shared amplifier must draw **less than 62.3 mW** with the nominal row coupling and control budget. At fixed 60 mW combined amplifier/control draw and nominal dynamic costs, aggregate throughput must exceed **0.83 Gvector/s**. Another 1 fJ of preparation per changed weight would consume more than the remaining margin. Separately, a study on an Er:TFLN multiwavelength amplifier obtained about 20 dB internal gain and a 4.36 dB noise figure for a 10 GHz comb. A different erbium amplifier sustained gain over 60 nm and delivered over 56 mW at one wavelength. The 50 mW *electrical* allocation, full-band gain flatness, and saturation at 20 ps for the present device are design targets. [Cai et al.](https://doi.org/10.1021/acsphotonics.4c01433) · [Broadband integrated amplifier](https://doi.org/10.1364/OE.558707)

## Nonlinearity, range and cascading

Moving further gain to the shared amplifier reduces row-pump energy but increases amplified spontaneous emission and the required input brightness. Holding the useful coupling at 10 pJ⁻¹ and the other base assumptions fixed gives these additional targets. The power entries are allocations to be tested at the stated gain and load.

| Net shared power gain | Allocated electrical power | Pump per row | Total fJ/MAC | Nominal random quadrature RMS | Maximum amplifier power below 10 fJ/MAC |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 (20 dB) | 50 mW | 131.4 fJ | 9.25 | 7.12% | 62.3 mW |
| 300 (24.8 dB) | 80 mW | 55.6 fJ | 8.79 | 7.42% | 99.8 mW |
| 1000 (30 dB) | 100 mW | 18.8 fJ | 9.15 | 9.41% | 114.0 mW |

The model integrates the ideal matched-triple down-conversion equations on 128 random unit rows and 16 signed random vectors with `‖x‖² = 128`, including back-action on every signal and pump tone. For real fields in units of square-root photons, `a_i' = p_i b`, `p_i' = −a_i b` and `b' = Σ p_i a_i` with a common interaction coefficient. In units of initial pump amplitude, `u = b/√P` obeys `u'' = (1 − D − 2u²)u` over interaction length `r`, with `D = ‖a(0)‖²/P` and initial derivative `√D cosθ`. The code checks the first integral, the undepleted field scale, zero response and integration convergence. [Propagation and energy calculation](../models/coherent_system.py)

| Configuration | Electrical fJ/MAC | Deterministic vector RMS, random | Deterministic field error, fully aligned row |
| --- | ---: | ---: | ---: |
| One shared amplifier, `r²/E = 10 pJ⁻¹` | 9.25 | 1.05% | 2.00% |
| All gain in rows, `r²/E = 9.94 pJ⁻¹` | 37.19 | 0.75% | 12.95% |
| All gain in rows, speculative `r²/E = 50 pJ⁻¹` | 9.04 | 3.63% | 42.97% |

For the shared-amplifier case, first-order coherent pump-quadrature uncertainty adds about 0.80% row RMS. Linearizing the pump with `P` photons gives variance `[N−1 + (r coth r)²]/(4P)` for a full real row on isotropic inputs. Combining this with 7% amplified noise and simulated 1.05% deterministic error gives **7.12% nominal real-quadrature RMS**. This calculation assumes independent additive noise and an ideal shared gain. A conservative remaining coherent field-error allowance is about **6.0%** if the unmeasured deterministic error adds in the same direction as the simulated one. Finite-packet mode leakage, timing, pump phase, multiplexing, amplifier ripple and cross-gain modulation must all fit inside it.

The aligned-row simulation assumes a linear shared amplifier. If **all 128 rows are identical and aligned with the input**, the desired output carries **68.3 pJ per vector**. At 1 Gvector/s the coherent output alone needs 68.3 mW. Restoring nearly all that energy in one nominal 50 mW electrical amplifier fails even with perfect pump-to-signal conversion. Use a measured output dynamic range and input distribution when applying the estimate. The full linear matrix is independently programmable, while the optical accuracy and energy specification depend on its operating range.

For several optical layers the added thermal fluctuations remain in the next input comb. In matched quadrature units, excess covariance above input vacuum obeys `C_next = W C_prev Wᵀ + (n_ex/2)I` in the ideal linear model with padded rows. Across orthogonal layers the per-tooth excess variance grows in proportion to layer count. Correlated rows can amplify noise faster. Reusing the same 7% one-layer figure at every boundary would understate the final error. A matched signed projection or direct coherent interference at the consumer reads the field. A downstream electronic readout or activation would require its own budget.

The decisive experiment is one bright row with the proposed spectral-temporal encoding. Measure its complex transfer for signed random and aligned inputs, including dummy padding, off-target idlers and delivered pump energy. Couple its idler through the intended WDM and gain path and measure restored quadrature noise, gain compression and excess power across the full comb bandwidth. Test two optical stages back-to-back to detect phase slips and noise carried forward. [Runnable model](../models/coherent_system.py)

```sh
python3 models/coherent_system.py
python3 models/coherent_system.py --coupling 1
python3 models/coherent_system.py --gain 300 --amp-mw 80
python3 models/coherent_system.py --gain 1000 --amp-mw 100
python3 models/coherent_system.py --row-only --coupling 50
python3 models/coherent_system.py --rate 0.1 --reuse 128
```
