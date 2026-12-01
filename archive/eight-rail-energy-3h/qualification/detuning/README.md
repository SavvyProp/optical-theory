# Sensitivity to the residual center phase mismatch

A uniform periodically poled guide has a center mismatch Δk₀ = kₚ − kₛ − kᵢ − 2π/Λ. This study offsets that quantity by ±0.35 rad/mm at the fixed comb carriers. For the 3.00 µm grating period used by Kumar et al., the offset is equivalent to a uniform period change of approximately ±0.50 nm. It also corresponds to about ±0.75 nm displacement of the phase-matching center when signal and partial-result carriers are tuned together near 1542 nm, using the source's group-index combination 2n_g,p − n_g,s − n_g,i = 0.176. Both are equivalent parametrizations of a residual optical mismatch. Local domain errors, thickness variations and a chirped grating can distort the acceptance shape in different ways. [Published type-II device and its 3 µm period](https://doi.org/10.3389/fphot.2022.951949)

There is experimental precedent for nanometer-scale shifts in the phase-matching center. A different wafer-scale frequency-mixer process calibrated systematic fabrication offsets and reported 73% of its SHG devices within 5 nm of their 737 nm harmonic target. A separate single-photon SFG ridge exhibited about 1 nm of tuning per kelvin in a different mode and wavelength combination. The ±0.35 rad/mm cases are explicit tolerance tests. Those manufacturing statistics and thermal response apply to the original devices. Assigning a yield or temperature excursion to the proposed type-II MVM requires measurements on its own guides. [Wafer-scale wavelength targeting](https://doi.org/10.1038/s42005-025-02068-3) · [Measured thermal shift in another SFG device](https://doi.org/10.1038/s41534-023-00704-w)

## Calibration and propagation

The compiler uses the known constant offset from `calibrated_phase_mismatch_rad_mm`. It defaults to the physical `phase_mismatch_rad_mm`, which gives a calibration for the actual guide. Keeping the calibration at zero while detuning the guide models a common change after the weight masks and pump top-up waveform have been programmed. Both default to zero for historical simulations. The same offset is applied to each of the 128 guides and to each of its 66 visits. The test holds native return optical phase, amplifier gain and group delays fixed to isolate this effect. An actual temperature change can perturb several of them together.

In a weak interaction the linear signal/partial-result aperture argument acquires the term Δk₀L/(2π) under the normalized sinc convention. The integral also gives the facet-referenced field phase exp(−i Δk₀L/2). The physical DFG solver rotates the high-mode phase only inside each three-wave mixing step and restores its physical basis immediately after that step. Thus the cold pump's linear propagation and the phase of a freely returned pump are preserved. Analytic two-band, complex-field and dark-native-input regression tests cover both signs. [Finite-waveform replay](../../replay.py) · [Regression checks](../../test_replay.py)

For the original group indices without quadratic dispersion, the first phase-matching zero reaches an extreme native tooth pair at 1.084 mm with Δk₀ = 0. A ±0.35 rad/mm offset brings one edge to that zero at approximately **1.022 mm**. The actual tests retain the Fig. 2c-derived quadratic modal dispersion and test every required tooth pair. An exact or near-zero in the weak compiler can preclude a dense mask even though center conversion is strong.

At 0.65, 0.90 and 1.05 mm, the calculated first-order residual mismatches that would bring the first zero to the edge are 3.87, 1.18 and 0.185 rad/mm, respectively. These correspond to approximate uniform-period offsets of 5.54, 1.69 and 0.27 nm. The usable pump budget generally deteriorates before a zero crosses a required pair.

## Results at fixed drive and amplifier settings

| Length | Centered guide (fJ/MAC) | −0.35 rad/mm, calibrated (fJ/MAC) | +0.35 rad/mm, calibrated (fJ/MAC) |
|---|---:|---:|---:|
| 0.65 mm | [225.61](../fig2-lengths/fig2-l065.json) | [226.89](l065-minus.json) | [227.15](l065-plus.json) |
| 0.90 mm | [290.43](l090-center.json) | [311.06](l090-minus.json) | [318.40](l090-plus.json) |
| 1.05 mm | [934.81](l105-center.json) | [Near-zero pairs](l105-minus.json) | [Near-zero pairs](l105-plus.json) |

The 0.65 mm guide required only **0.57–0.69% more energy** after recalibration. Its cumulative two-stage full-field error on these three vectors was 22.78% for both detuned cases versus 22.89% at center. Extending to 0.90 mm raised the detuning penalty to **7.1–9.6%**. At 1.05 mm, even the centered guide's weakest pair had only 0.0216 of its phase-matched field amplitude. The negative and positive offsets pushed 48 and 68 required pairs, respectively, below the compiler's 0.01 relative-field threshold. A weak worst-case interaction makes an arbitrary dense matrix expensive or unreachable in this operating range. [All field, gain, aperture and energy measurements](comparison.csv)

In the additional +0.35 rad/mm case at 0.65 mm with the original zero-detuning masks and original calibrated refill, the fixed programmed optical drive kept the price at **225.61 fJ/MAC**. The optical-field errors were **15.29% / 22.54%**, and minimum local gains were **+0.263 / −0.085 dB**. The unchanged energy follows from the fixed feeds. This single shared offset and three-vector probe set cannot characterize random per-guide drift or tail accuracy. [Untracked drift](l065-untracked-plus.json)

## Reproduction

The 1024-square controls use the same independently drawn matrices, same three probe vectors, the paired 4.5 mm drive, shared 9 dB input amplifiers, 43 dB row amplifiers, six Gauss interaction points, and 96 resident-weight reads used in the matched length study. The optical pump return is 3.3 dB. The electrical ledger charges 1.5 dB for fresh pump ingress and assumes 10% source efficiency. It includes the separately gated input and partial-result loops. Each sweep point runs as a separate process, sequentially.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python archive/eight-rail-energy-3h/qualification/detuning/run.py
python archive/eight-rail-energy-3h/qualification/detuning/summarize.py
```
