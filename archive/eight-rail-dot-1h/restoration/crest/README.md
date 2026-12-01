# Crest factor and the dot multiplier's operating range

With the same vector norm, a dense Householder matrix can concentrate essentially all output energy into one 0.316 ps native temporal mode. The input amplifier of the next stage must also handle that physical word. A passive space–time mixer reduced the modeled single-coordinate peak entering output restoration from 212 W of *desired amplified signal* to 17.5 W, but still gave 47%/54–55% one-/two-stage field error with matching input and output networks. An adversarial change of matrix recovered an amplifier-focused word and almost 87% first-stage error. All results here are simulated. The full-array qualifier independently measures the DFG, mux and gate in the complete layout. [Frozen space–time panel](space-time.csv) · [Full-system simulations](../../qualification/)

## Measured operating range in simulation

The separable test uses the fixed 8 dB front PSA, 40 dB output target, 500,000 photons per unit coordinate, 1.7 dB return and finite DFG noise from the full-array tune-01 proposal. The actual input and output PPLN fields and hot reservoirs propagate. The intervening selected-dot operator applies a calibrated matrix to the incoming finite native record. The reported RMS includes both guard words and all complex field errors. At fixed vector norm √1024, the first Householder map places the stated energy fraction on coordinate 64. The remaining energy is distributed with independent signs. The second map takes that same target into an independent dense signed output. Each of the two matrix/quantum seeds includes six reads. These examples bound a useful empirical range for that construction. [Raw operating-range replay](validation.csv)

| Fraction of squared norm on one coordinate | Desired pre-amplifier field, expressed at restored output power | Peak/mean power | Stage 1 RMS | Stage 2 RMS | Worst local stage gain |
|---:|---:|---:|---:|---:|---:|
| 1% | 2.12–2.20 W | 10.4–10.7 | 10.9–11.2% | 15.5–15.7% | +0.148 dB |
| 2% | 4.24–4.35 W | 20.8–21.3 | 11.5–11.8% | 15.9–16.5% | +0.152 dB |
| 4% | 8.48–8.63 W | 41.6–42.2 | 13.5–13.9% | 16.5–18.1% | +0.136 dB |
| 8% | 16.97–17.17 W | 83.1–83.9 | 18.7–19.2% | 17.6–20.1% | −0.036 dB |
| 16% | 33.94–34.21 W | 166–167 | 28.4–29.0% | 21.4–23.4% | −0.641 dB |
| 100% | 212.08 W | 1,038 | 86.2% | 87.9–88.0% | −19.521 dB |

The average useful power of a unit-variance rail before terminal pre-emphasis is 128 × 500,000 × hν / 41.667 ps ≈ 0.198 W. The second column describes the signal crest before saturation. Pump peak and actual clipped native signal peak have separate fields in the CSV. The four-percent example has a coordinate amplitude of 6.4 at an input RMS of one. The randomly generated dense matrix tests had 11.3–11.4% / 16.2–16.4% RMS with the unmodified amplifier. The distributions and peak-to-average ratios matter alongside vector norm.

## Static optical implementation and adversarial limit

Two three-layer Walsh interferometers and eight differential delay arms implement Hᵀ diag[exp(−iωτⱼ)] H. Each H comprises twelve fixed 2×2 couplers. For delay-bin weights (1,2,4), binary combinations span 0–7 bins. The maximum physical delay is 2.210 ps, or 0.301 mm of differential guide at group index 2.2. The receiver deskews by 1.105 ps. Each route traverses six couplers. We charge 0.10 dB per crossing and 0.76 dB/cm on each differential guide. A second such circuit before the front PSA uses complementary positive lengths. It doubles the coupler inventory to 48 for the two interfaces. Relative path phases require static calibration. Physical area includes the couplers, phase settings, and routing in addition to the differential guide length.

The paper-level loss budget should retain a sensitivity at 0.2 dB per site. A TFLN 2×2 splitter paper reports measured excess below 0.2 dB over 1400–1700 nm. Raising the assumed site loss from 0.10 to 0.20 dB adds 0.60 dB per network. The dense matrix-pump correction then increases by approximately 15% per network at fixed external field. Broadband coupling imbalance and phase drift require measured calibration. [Published splitter](https://opg.optica.org/jlt/abstract.cfm?uri=jlt-43-24-10980)

The output-mask compiler inverts the sampled three-word physical transfer by regularized real least squares. It restricts each optical block to the existing 128 real coordinates and applies the archived terminal pre-emphasis once. Algebraic weight-program residual is 5.6 × 10⁻¹⁶ for (1,2,4). The finite word and four guard degrees of freedom remain limiting. The static residual is 13.1% before the loaded PSA when averaged over all 128 basis coordinates. Allowing four additional independently programmable real guard directions inside the device lowered this linear diagnostic to 7.2%. The replay and public full-array interface use the original 128-dimensional compiler.

| Physical layout | Random dense RMS, stages 1 / 2 | Entire output on coordinate 64 | Output chosen to focus inside a PSA | Matrix pump scale for dispersed weights |
|---|---|---|---|---:|
| Original | 11.3–11.4% / 16.2–16.4% | 86.2% / 87.7–87.8% | 85.7% / 87.2–87.3% | 1.000 |
| Output space–time network | 16.2–17.3% / 22.8–22.9% | 45.5% / 91.9% | 86.6% / 83.9–84.0% | 1.129 |
| Input and output space–time networks | 22.8–25.2% / 29.0–30.9% | 47.0–47.2% / 54.2–54.9% | 86.9–87.0% / 88.3–88.5% | 1.258 |

The worst sampled local gain on the fully focused coordinate improved from −19.56 to −6.48 dB with both networks. Changing its orientation to put the crest inside the amplifier gave −19.94 dB. The matrix-pump scale is the mean squared programmed-row correction for independent dispersed weights. Its precise value on a particular matrix requires a finite DFG repricing. [Space–time results](space-time.csv) · [Implementation and full-array API](spacetime.py)

A unitary rotation can redistribute a given load. For any fixed lossless orthogonal rotation, the input maximizing one row's temporal sample is the normalized conjugate of that row in the external basis. Its operator norm survives the rotation. With signed-real Hermitian encoding all sampled fields share a common quadrature, so a real target realizes this adversarial construction. For a *given* logical matrix W, a sampled temporal-field map A gives sharp peak-amplitude bounds maxᵢ ‖(AW)ᵢ‖₁ for input coordinates in [−1,1], or R maxᵢ ‖(AW)ᵢ‖₂ for an ℓ₂ ball of radius R. This permits a design-specific input scaling certificate. Its cost includes reduced SNR or the extra restoration required to recover the original output amplitude. Tests here use four samples per optical bin. A continuous-time guarantee also needs an interpolation margin. [Bound calculation](bounds.py) · [Independent examples](bounds.json)

Intrarail all-pass rings were tested independently. Each ring uses a physical recirculating single-bus transfer with power attenuation and insertion loss, and the output masks compensate its finite-word sampled response. The two-ring design with 1.26/3.47 ps round trips plus a rail transform reduced a fully focused first-stage error to about 25%, but dense first-stage error reached 27% and the group-delay range extended to 20 ps. The shared input PSA still saturated on the second concentrated call. [120 screened cases](screen.csv) · [150 held-out ring/control cases](validation.csv)

To attach the default output network, instantiate SpaceTime on each final NativePSA, call its program method on the entire eight-rail real row array before construction, retain the existing per-tooth terminal trim, then call decode on the complete post-PSA optical field. Pass vacuum=True for the noisy trajectory and False for its paired coherent trajectory. With both=True, also call encode on the physical input before the front PSA. Both networks and all incurred loss then enter the programmed weights. [Callable interface](spacetime.py)
