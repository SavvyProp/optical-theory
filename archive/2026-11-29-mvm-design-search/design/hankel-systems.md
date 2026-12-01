# Full-output Hankel representations for a dense MVM

In the archived DFG convention a guide produces the vector `z[i] = Σⱼ h[i+j] conj(x[j])` up to common conversion gain. Reversing an index gives the SFG convolution convention. Referenced FWM can implement the same indexing with a fixed optical reference included in the ledger. Every one of the 128 retained output frequencies goes forward. One 255-tooth program supplies the 255 anti-diagonals shared by the 16,384 entries of one factor. [Original data-loop design](../archive/2026-11-25-mvm/notes/scattering_multipliers.md#repeated-hankel-multiplication-in-a-data-loop)

| Representation at width 128 | Coverage | Hardware consequence |
|---|---|---|
| Serial product of independent Hankel matrices | 65 factors suffice generically over the complex field. Published sufficient counts are 130 for every invertible matrix and 261 for every matrix. The factors can be complex for a real target. | The archived generic design uses 66 visits to return to the launch band. Each factor acts on the field that survived the preceding factor. |
| Sum of products of two Hankels | The archive constructs **every signed-real or complex matrix with 64 pairs**. Its rank lower bound makes 64 the exact worst-case minimum for this family. | 128 guide encounters and 64 partial output vectors to add. Only two conversions are in series on each optical branch. |
| Hankels with fixed input phases and a signed output | **64 single-Hankel visits** exactly represent every signed-real matrix with complex pumps and a final real-quadrature projection. The archive used a full Fourier or Walsh expansion. | All 128 in-band outputs participate on every visit. Phase-correct temporal collection or signed charge accumulation has to be priced. |

The serial bounds concern unrestricted factors and give no guarantee on conditioning or intermediate optical power. The archived sum-of-pairs proof is in section 7 of `hankel_monarch/limitations.md` in the source bundle. We independently reran its archived Vandermonde compiler on a supplied real random orthogonal target at width 128. Its 64 pairs reconstructed all 16,384 entries to **1.60 × 10⁻¹³ relative Frobenius error** (QR seed 271828, positive diagonal of R, compiler seed 1). The proof allows all-real factors. This numerical check used complex coefficients. [Ye and Lim](https://www.stat.uchicago.edu/~lekheng/work/toeplitz.pdf) · [Archived source bundle](../archive/2026-11-25-mvm/archive/README.md#original-notes-code-and-results) · [64-visit signed Fourier construction](hankel-fourier-sum.md)

## Compile the supplied matrix before pricing the optics

For a target W form its interior diagonal difference `D[i,j] = W[i+1,j+1] − W[i,j]`. In H(a)H(b) the interior summands telescope, giving `D[i,j] = a[n+i]b[n+j] − a[i]b[j]`. A pair supplies two rank-one terms in D. The archived fixed-mask compiler packed two columns of D per pair. An archived Stein-displacement fit used singular vectors as an initialization. Our compiler takes the SVD of the **interior** D and assigns two singular terms per pair to the high and low pump indices. The residual has constant diagonals and can be applied as H(t)J, where J reverses frequency order. This gives at most **ceil(rank(D)/2) + 1 pairs** in exact arithmetic. Adding bare Hankels alone always leaves a Hankel matrix. [Archived column compiler](../archive/2026-11-25-mvm/notes/fwm_multiplier_choice.py) · [Archived displacement fit](../archive/2026-11-25-mvm/notes/hankel_state_fit.py) · [Rank-adaptive compiler](../models/hankel_displacement_pairs.py)

| Supplied 128 × 128 test matrix | Rank of D | Pairs used | Relative reconstruction error | In-band energy at equal passive sum port |
|---|---:|---:|---:|---:|
| Dense Toeplitz | 0 | 1 | 2.7 × 10⁻¹⁶ | 100% |
| Dense Hankel product plus Toeplitz | 2 | 2 | 4.3 × 10⁻¹⁶ | 29.76% |
| Dense random orthogonal | 127 | 65 | 1.5 × 10⁻¹⁴ | 0.0072% |
| Diagonal ramp | 127 | 65 | 3.0 × 10⁻¹⁶ | 2.03% |

The last column uses `||Σ Pₜ||²_F / (K Σ ||Pₜ||²_F)` for these particular partial matrices, K branches, and isotropic input. Its starting point is the raw in-band partial vectors. Their generation, amplification and native output restoration carry additional costs. Branch scaling, a different compiler or electronic summation changes this calculation. Truncating the orthogonal example to 16 displacement terms gave 246% matrix error with this compiler, despite using only nine pairs. The short representation is useful for low displacement rank. Generic targets require their own full reconstruction and power check.

## Where the energy goes

For isotropic input and a nonzero pump h, the fraction of generated idler-family energy in an n-tooth window in the flat weak model is `Σₛ ℓₛ |hₛ|² / (n Σₛ |hₛ|²)`, where ℓₛ is the length of anti-diagonal s. Equal powers on the 255 teeth give **128/255 = 50.2%**. There are 382 possible full-family output bins. A subsequent passive sum can discard much of the light that landed in band. In the 64-visit signed Fourier construction, the useful signed-field power after an ideal equal-weight passive collector is **1/128 of the total generated idler-family power** for isotropic data, even though roughly two thirds falls in band before collection on diffuse dense weights. Reading and adding charges changes the loss and noise calculation. [Fourier spectral check](hankel-fourier-sum.md) · [Charge integration and shot noise](hankel-accumulation.md)

The archive's rebalanced 66-visit FWM product cost **81.1 fJ per final dense MAC**, with **42.75% calibrated deterministic field RMS** on one factor-generated program. Its retained-to-next-pass power fraction was about 0.235 in the balanced-factor budget. The two-beam DFG version at its 10% added-noise operating point cost **146 fJ/MAC** and separately gave **40.02% deterministic field RMS**. The earlier 64 × 64 two-DFG temporal sum lost 58.3–58.4 dB on its dense test. These simulated operating points have different gains, precision tests and boundaries. At 128² the entire 10 fJ/MAC allowance permits only **2.48 pJ electrical per visit** on a 66-visit product, even before paying for optical interfaces. [FWM and DFG budgets](../archive/2026-11-25-mvm/notes/scattering_multipliers.md#replacing-fwm-with-dfg-in-one-128-wide-recirculating-cell) · [Two-stage power test](../archive/2026-11-25-mvm/archive/README.md#why-we-retired-the-multiplier)

```sh
OPENBLAS_NUM_THREADS=1 python3 models/hankel_displacement_pairs.py
OPENBLAS_NUM_THREADS=1 python3 models/hankel_fourier_sum.py
```
