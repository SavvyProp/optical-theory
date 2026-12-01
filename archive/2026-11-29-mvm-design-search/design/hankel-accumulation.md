# Detecting and accumulating full Hankel output combs

An arbitrary signed-real 128 × 128 matrix can be represented by 64 phase-coded Hankel contributions. Each guide encounter produces all 128 row partials. Their signed sum is the requested MVM. For a diffuse matrix the model sends **66.67% of the generated idler-family energy into the accepted band** on average. After a passive temporal combiner, the useful real field accounts for **1.17% of the energy that reached its 128 in-band inputs**, under the same ensemble. A charge-integrating receiver avoids building that temporal combiner and must still pay the shot noise from all 64 measurements. [Compiler and full convolution check](../models/hankel_fourier_sum.py) · [Archived coherent summation and fan-in analysis](../archive/2026-11-25-mvm/notes/scattering_multipliers.md#viability-of-a-34-factor-writable-matrix)

## Optical path and phase programming

For even `N`, put `K=N/2`, `θ_m = 2π(m+½)/N`, and `D_m[c,c] = exp(iθ_m c)`, for `m=0,…,K−1`. Compile each anti-diagonal of a real matrix `W` into pump coefficients

```text
h_m[s] = (2/N) Σ_c W[s−c,c] exp(−iθ_m c),  with out-of-range entries zero
z_m[i] = Σ_c h_m[i+c] exp(iθ_m c) x[c]
y[i]   = Re Σ_m z_m[i].
```

The other half of the Fourier basis is the complex conjugate of the first. Adding the paired components gives the exact real matrix. Input values can have either sign. A complete complex-output calculation on arbitrary complex inputs needs its own representation and energy accounting.

## Why 64 visits are necessary for this additive family

Consider every implementation of the form `W[i,c] = Re Σ_m h_m[i+c] d_m[c]`. Both the entire pump and the entire complex diagonal mask may be chosen afresh for each matrix and each visit. Restrict the sum-index variable `s` and column `c` to `0,…,N−1`. The real matrix `B[s,c] = Re Σ_m h_m[s] d_m[c]` has rank at most `2K` for `K` visits, because the real part of each complex outer product has real rank at most two. The entries below and on its diagonal obey `B[s,c] = W[s−c,c]` whenever `s≥c`. Entries above its diagonal can take any values the program permits.

Choose an explicit dense target. Set row zero to all 2. In every other row `i`, set column `N−i` to 8 and all other entries to 1. Subtracting half of row zero from each other row leaves one nonzero entry in each of the distinct columns 1 through `N−1`, proving full rank. Normalize each row to unit norm. Write `a=1/√N` for row zero's resulting entries and `b=1/√(N+63)` for the ordinary entries in the remaining rows. In the strictly lower triangle of `B`, the corresponding target entries all equal `b` because the exceptional entries have `i+c=N`. Its diagonal entries all equal `a`. Consequently `B−b11ᵀ` is upper triangular with nonzero diagonal `a−b` regardless of the unspecified upper entries. Its rank is `N`, so `rank(B) ≥ N−1` and `K ≥ ceil((N−1)/2)`.

For even `N=128` the lower bound is **64**. The Fourier construction attains it for every real target, establishing exact worst-case optimality for this additive class. The basis simulation reconstructed the normalized positive, full-rank witness with **4.83 × 10⁻¹⁵** relative error at 64 visits. Its accepted-band fraction was 77.28%. The algebra establishes the number of visits for exact representation. In fact the same witness admits **1.60% relative Frobenius error with one Hankel factor** by choosing `h[N]=8b` and all other coefficients equal to `b`. Only row zero differs, by `a−b` in each entry. The error tolerance, target ensemble and conditioning of approximate completions determine how many visits are needed for approximate inference. [Compiler and optical convolution check](../models/hankel_fourier_sum.py)

### A bound at 10% relative error

A second dense, full-rank, unit-row target requires **at least 32 visits** if every matrix must achieve 10% relative Frobenius error. At width 128, let the permutation matrix `P` have ones at `(126−2c,c)` and `(127−2c,64+c)` for `c=0,…,63`. Define

```text
ε = 1/√128
a = √(1+2ε+128ε²)
W = (P + ε11ᵀ)/a .
```

Consider the whole sum-index completion, which has 255 rows and 128 columns. Two disjoint 64 × 64 submatrices are fully specified. The first uses sum indices 63 through 126 and columns 0 through 63. The second uses sum indices 128 through 191 and columns 64 through 127. Each is the 64 × 64 reversal permutation plus `ε11ᵀ`, divided by `a`. Each has singular values `(1+64ε)/a` once and `1/a` 63 times. The two sets of entries map to distinct entries of the physical target. A candidate with `K` masked Hankel visits has real rank at most `2K` in either submatrix. For `1 ≤ K < 32`, the squared error from the discarded singular values in the two blocks is at least `2(64−2K)/a²`. Dividing by `||W||²_F=128` and taking the square root gives **47.93% at 16 visits**, **16.94% at 30**, and **11.98% at 31**.

For isotropic unit-variance inputs the relative Frobenius error is the relative field RMS obtained by pooling squared errors and target powers over the population. The 64-slot compiler reconstructed this second witness to **6.24 × 10⁻¹⁵** relative error. [Executable witnesses, singular values and full optical basis replay](../models/hankel_masked_bounds.py)

### A 32-visit construction with matrix-dependent amplitude and phase masks

In the same additive family, **32 visits suffice for a generic real matrix exactly, and for every real matrix to arbitrary positive tolerance**, when internal field magnitudes and programming precision are unrestricted. This makes 32 the worst-case visit count at 10% ideal relative Frobenius tolerance under those assumptions. Each visit now requires the **data** to acquire a different matrix-dependent complex diagonal mask, in addition to its programmed Hankel pump.

To see this, regard each specified entry `W[s−c,c]` as an edge between sum-index vertex `s` and column vertex `c`. Each sum-index vertex sees a contiguous interval of columns. This graph is chordal bipartite. In an induced cycle with three or more columns, every two columns joined through a cycle row would have to be consecutive in the ordered set of cycle columns, since any intervening column would provide a chord. Consecutive pairs on a line cannot close such a cycle. The largest fully specified square has size 64. In general, `q` columns have at most `N−q+1` common sum indices, and the 64-square in the finite-accuracy proof attains the bound.

For a chordal bipartite pattern, the generic real completion rank is the size of its largest completely specified square. In particular a real partial matrix whose fully specified minors are nonzero admits such a completion. A generic 128-column target therefore has a real factorization on its specified entries of the form `W[s−c,c] = Σ_j U[s,j] V[c,j]` with 64 real terms. Pairing columns as `h_m=U[:,2m]+iU[:,2m+1]` and `d_m=V[:,2m]−iV[:,2m+1]` gives 32 complex masked Hankel visits. Any exceptional target can be perturbed by an arbitrarily small amount to have nonvanishing specified minors. The exact 64-visit witness shows why limiting programs can need unbounded internal fields. [Bernstein, Blekherman and Sinn, Theorem 5.3](https://arxiv.org/abs/1802.09513)

The numerical compiler starts with a fully specified central 64-square. It extends the real factors by solving for each newly determined row or column and rebalances their shared coordinates. Complex data masks are normalized to maximum amplitude one, with the reciprocal scaling applied to the pump. Pump coefficient norms, mask transmission, conditioning and full optical basis error are reported for every program. An amplitude-varying mask each pass also requires data replay or a physical route delivering the necessary original tooth brightness on that pass. A passive later mask cannot undo an arbitrarily deep earlier attenuation. [Completion and phase-only compilers](../models/hankel_completed_masks.py)

Across four normalized Gaussian matrices the direct 32-visit completion needed pump factors of **5.3 × 10²² to 2.8 × 10³²** relative to the fixed 64-visit Fourier construction when prescribed the same incident data brightness and common readout gain. Three reconstructed within 0.16% in double precision. One lost order-one relative accuracy. These are results for this compiler and gauge choice. They illustrate the cost of cancellations in those programs. [Full optical basis audit](../results/mvm-hour/hankel-completion-phase-fits.jsonl)

### Phase-only masks fitted to the supplied matrix

A more useful numerical program fits **unit-amplitude data masks**. Holding their phases fixed makes each anti-diagonal's pump a regularized linear least-squares problem. The optimizer updates the mask phases using the residual derivatives and repeats. Every visit still produces all 128 complex Hankel partials. The comparison below uses four independent row-normalized Gaussian matrices. Each reported optical reconstruction propagates the programmed convolution on all 128 basis inputs. The pump ratio compares common-gain strong-LO operation at identical incident data brightness and shot-error allocation with the 64-visit Fourier construction.

| Visits | Ridge penalty | Ideal signed field RMS across four matrices | Mean pump ratio | Mean pump ratio after assigning fit error and strong-LO noise a 10% total RMS budget |
|---:|---:|---:|---:|---:|
| 32 | 0.3 | 6.64–6.98% | 1.019 | 1.90 |
| 40 | 1.0 | 2.54–2.60% | 0.740 | 0.79 |
| 40 | 0.3 | 0.85–0.89% | 0.775 | 0.78 |
| 48 | 0.3 | 0.53% | 0.744 | 0.75 |
| 64 fixed Fourier | — | Below 10⁻¹³ | 1.000 | 1.00 |

At 40 visits, the 0.3-ridge fits average **4.08 fJ/MAC for just the pump and the two bright native carrier sources** in an optimistic calculation with a 4× loaded slope. This calculation optimizes the input brightness, number of input copies, and weighted charge gain given ordinary 0.2 dB data loss per encounter. Imposing 0.2 dB additional insertion per programmable phase mask raises these three rails to 5.83 fJ/MAC. At 1.2 dB insertion they cost 11.56 fJ/MAC. The analogous fixed 64-visit program gives 5.85 fJ/MAC with its known ramps implemented in pump and LO. These screens omit finite LO, charge electronics, phase programming and nonlinear distortion. [Programs, basis results and source screens](../results/mvm-hour/hankel-completion-phase-fits.jsonl)

The 40-visit program adds **5,120 row-independent data-tooth phase settings per matrix**. An assumed 60 fJ per fresh setting costs **307.2 pJ/vector, or 18.75 fJ/MAC**, before any optical rail. A general learned mask cannot be obtained from one linear phase ramp on the pump and one on the LO. The waveguide still has two optical operands, but the learned schedule needs matrix-dependent control of a separate data phase shaper. Storing the masks across repeated matrix uses can move programming energy to a different operating regime and requires the physical mask states and routing that deliver each mask to the right pass.

A control with **no matrix-dependent data phase settings** uses the same geometric half-offset masks on a shorter grid of length `q=2K`. They satisfy `d_m(c+q)=−d_m(c)`. Each anti-diagonal has contiguous input columns. With `N/2 ≤ q ≤ N` an input address occurs at most twice modulo `q`. A colliding pair of entries `a,b` is replaced by `(a−b)/2,(b−a)/2`, its least-squares projection onto opposite signs. All unpaired entries are represented exactly. Across the whole matrix there are `(N−q)²` collisions. For uncorrelated, equal-variance entries the square root of the ratio of expected squared error and expected total squared signal is **`(N−2K)/N`**. This gives 9.375%, 6.25% and 3.125% ideal field RMS for 58, 60 and 62 visits respectively. A particular matrix can have a different error. This is an approximation with fixed known optical ramps and independent anti-diagonal weights. [Fixed-grid compiler](../models/hankel_completed_masks.py)

### A two-guide implementation with 40 visits

Two copies of the same signed 128-tooth data comb enter two loops. Each loop processes twenty visits through one nonlinear guide, with a fresh 255-tooth pump and 128 data-tooth phase updates per visit. A spectral shaper retains the native data band and applies the difference from the preceding mask to the surviving data. The two banks of 128 balanced receivers integrate the signed row partials. With a 4 ns vector interval, every 200 ps station slot contains one 20 ps packet with 180 ps available between packets. A 600 ps round trip visits all twenty slot positions, and three interleaved vectors need independent charge storage. The design uses two nonlinear guides, 256 receiver pairs, 256 programmable data phase channels, 768 charge-integration cells and a 128-tooth output writer. A 50 GHz 128-channel sorter and shaper must realize these complex mode transformations on finite packets while meeting the indicated per-visit loss and timing. Fresh matrix compilation and upstream electrical fetching of the optical matrix are outside the light-input boundary.

Four held-out matrices each act on 12 signed inputs. Independent Poisson difference counts, reset noise and writer errors produce 48 receiver draws per input. A separate fifth matrix sets the input/output brightness, local-oscillator energy and one readout gain for all four programs. The simulator carries the depleted data into each subsequent visit and includes emission into unwanted idlers. At 0.25 Gvector/s and a 4× loaded slope, the following are complete conditional stage estimates.

| Extra programmable mask loss/visit | Planned total RMS before nonlinear propagation | Electrical fJ/MAC across four matrices | Regenerated field RMS across four matrices |
|---:|---:|---:|---:|
| 0.2 dB | 6% | 43.76–43.84 | 9.01–9.41% |
| 0.2 dB | 8% | **37.01–37.07** | **9.17–9.51%** |
| 0.2 dB | 10% | 33.98–34.02 | 10.58–10.97% |
| 1.2 dB | 8% | 102.95–103.54 | 21.46–22.11% |

For the first 8%-planned matrix at 0.2 dB, the two native light sources use 98.04 pJ/vector and the pumps use 98.31 pJ. The LO uses 9.22 pJ. Receiver reads consume 30.72 pJ, two comb-driver banks consume 15.36 pJ, and charge steering is allocated 25.60 pJ at 5 fJ per row per encounter. Control and route/hold use 22 pJ. Data phase settings consume 307.2 pJ. Removing that update rail in isolation still leaves **18.26 fJ/MAC** and a resident implementation would require additional hardware. The 120 fJ receiver charge is incurred once per integrated row per lane. Electronics that incur 120 fJ on every row visit would add another 35.63 fJ/MAC. The simulation assumes coherent locking, flat SFG response and ideal spectral sorting within the stated insertion losses. Actual finite-packet mask fidelity, integrated charge capacity and controller energy are component targets. [Complete stage model](../models/phase_masked_stage.py) · [All matrices, energy rails and noise settings](../results/mvm-hour/fitted-hankel-stage.jsonl)

### Comparing full-output charge stages at the same vector rate

The physical control moves fixed geometric ramps to the pump and LO. The actual data can then keep its native phases. A six-stage binary delay bank plus one common LO phase per lane selects the reference ramp. Each binary stage is allocated 0.2 dB excess loss. A reference burst of length 1.5 comb periods covers the largest delay. The model charges 60 fJ for each delay-bit and common phase setting on every visit. It directly propagates the programmed pump, depleted data, idler and selected LO phase. A second variant fits just one residual phase per contiguous band of data teeth in addition to the known geometric ramp. A 56-visit, 16-band fit needs 896 data phase updates. A 48-visit, 32-band fit needs 1,536. The table uses a separate factory matrix for the port brightness and read gain, and reports the ranges over three or four held-out matrices.

| Full-output program at 0.25 Gvector/s | Nonlinear guides | Balanced receivers | Matrix-dependent data phase settings/vector | Electrical fJ/MAC | Actual regenerated RMS |
|---|---:|---:|---:|---:|---:|
| 64 fixed ramps, exact arbitrary-real map | 4 | 512 | 0 | **21.09–21.12** | **9.58–9.89%** |
| 60 fixed ramps, approximate | 4 | 512 | 0 | 27.67–27.70 | 8.81–10.03% |
| 56 ramps with 16 fitted phase bands | 4 | 512 | 896 | 27.10–27.20 | 9.2–9.5% |
| 48 ramps with 32 fitted phase bands | 4 | 512 | 1,536 | 29.41–29.51 | 9.2–9.6% |
| 40 independently fitted phase masks | 2 | 256 | 5,120 | 37.01–37.07 | 9.17–9.51% |

All rows assume 4× useful SFG slope at 20 ps and the same ±3 native writer. The grouped and fully fitted variants assume 0.2 dB extra insertion on every data-mask encounter. Fewer visits reduce the stream of signed partials. The extra phase channels and the smaller remaining error budget can cost more than they save. The 40-visit implementation halves the number of installed guides and balanced receivers in this comparison. [Exact fixed-ramp guide and rate sweep](../results/mvm-hour/hankel-fixed-guide-rates.jsonl) · [Fixed-ramp precision sweep](../results/mvm-hour/hankel-geometric-64.jsonl) · [60-visit control](../results/mvm-hour/hankel-geometric-60.jsonl) · [16 phase bands](../results/mvm-hour/hankel-grouped-stage-56.jsonl) · [32 phase bands](../results/mvm-hour/hankel-grouped-stage-48.jsonl)

At the 1× reference slope, four guides at 0.25 Gvector/s give **31.09–31.15 fJ/MAC and 9.28–9.58%** on the same four held-out matrices. A two-guide exact program at 0.125 Gvector/s gives **24.31–24.38 fJ/MAC and 9.39–9.68%** at 4×. This comparison changes vector rate and installed receiver count as well as recirculation depth. [One through sixteen guides with fixed native signals and factory gain](../results/mvm-hour/hankel-fixed-guide-rates.jsonl)

A **single physical guide** can execute the same exact 64-visit program at **0.0625 Gvector/s** with a 250 ps station slot, 750 ps round trip, 128 receivers and 384 integration cells. At the reference slope, spending 0.63× the balanced pump allocation and increasing input brightness reciprocally gives **78.18–78.45 fJ/MAC and 9.60–9.85%** over four matrices. The first program spends 307.63 pJ on its pumps and 768.02 pJ on native carriers. This uses one nonlinear guide but pays for sixty-three lossy data returns. [Single-guide source-balance sweep](../results/mvm-hour/hankel-one-guide-balance.jsonl)

## Moving the fixed Fourier mask to the pump and receiver

One realization leaves the original data comb unchanged. Write `exp(iθ_m s) h_m[s]` on the pump. The contribution from column `c` to row `i` uses `s=i+c`, so rotating the detected idler by `exp(−iθ_m i)` recovers `exp(iθ_m c)` on that term. A per-slot linear phase ramp on the local oscillator (LO) supplies the rotation. A switch that only steers optical power cannot generate it. The pump and reference sources must furnish these phases over the occupied bandwidth. For SFG, put logical pump coefficient `s` on physical tooth `2N-2-s` and read logical row `i` at physical idler `2N-2-i`. With input tooth `c` left on its native ascending grid, the sum frequencies coincide. The output writer maps the logical rows back onto the original data carriers. At 50 GHz pitch there are 255 pump teeth spanning 12.7 THz, and 128 selected idlers spanning 6.35 THz.

The paired pump and LO linear ramps above implement exactly one input diagonal `d_m[c]`, so the rank proof applies to that hardware arrangement. General, independently programmable row and column masks on every pass give terms `r_m[i] h_m[i+c] d_m[c]`. Their row factor can depend on `s−c` in the completion and changes the proof. Serial Hankel products likewise have a different representation.

Fresh pump packets and a fresh, empty idler band are assumed on every encounter. One can pass surviving **original data** on to the next encounter or supply input copies. The receiver sums the selected signed charge over the appropriate visits, then regenerates the complete native output comb once. Reinjecting the **generated idler** as the next data field instead computes a serial product of Hankel factors. Coherently retaining a partially accumulated idler in the mixer would require propagating it together with the data, including backconversion and loss. [Archived product loop](../archive/2026-11-25-mvm/notes/scattering_multipliers.md#repeated-hankel-multiplication-in-a-data-loop)

## Spatial and temporal collection

Assume flat weak coupling, equal frequency spacing, comparably transmitted idler teeth, and isotropic signed inputs with unit variance. Normalize every matrix row to unit norm. For a diffuse ensemble take second moments `E W[i,c]² = 1/N` and zero correlations between different entries. Define `n_s` as the number of matrix entries on anti-diagonal `s`. Its lengths run from 1 up to `N` and back to 1. Half-basis Parseval gives

```text
Σ_m |h_m[s]|² = (2/N) Σ_{i+c=s} W[i,c]²
Σ_m ||h_m||² = (2/N) ||W||_F² = 2.
```

There are `3N-2=382` raw idler frequencies. Summing over all of them and over slots gives `E Σ_m ||z_m,raw||² = N Σ_m ||h_m||² = 2N`. Summing over only the `N` selected outputs gives `(2/N²) Σ_s n_s² = 4N/3 + 2/(3N)` in the diffuse ensemble. The ratio of ensemble-average energies is `(2+1/N²)/3`. For a particular matrix the ratio is `Σ_{i,c} n_{i+c} W[i,c]² / (N ||W||_F²)`. It equals 1 for reversal and `1/N` for a lone corner coefficient. These are fractions within the generated idler family. Absolute conversion also depends on the pump, input, and guide.

A lossless equal-weight temporal collector puts `Σ_m z_m / √K` into one output packet. Its desired real quadrature has expected energy `N/K`. Dividing by the complex in-band energy across the `K` inputs gives `3/[K(4+2/N²)]`, or 1.17% at 128. Unused power can emerge from the other temporal ports or in the imaginary quadrature. The calculation assumes equally scaled contributions. A passive division of one input among `K` copies introduces another `1/√K` in field relative to launching that same input brightness separately in every slot.

Combining both ratios gives **1/128 of all generated idler energy at the final useful signed output**. This particular ratio also holds for any fixed nonzero real matrix in the 64-slot construction under isotropic unit-variance inputs. Across all slots the signal-generated idler family carries `N Σ_m ||h_m||² = 2 ||W||_F²` on average. The desired real quadrature after the equal-weight collector carries `||W||_F² / K`, giving `1/(2K)=1/N`. The diffuse-matrix assumption enters the split between frequency selection and temporal collection. A compiler exploiting a special matrix with fewer passes changes the calculation.

## Receiver shot noise and pump delivery

Write the detected coherent field in row `i`, slot `m` as `β z_m[i]`, using the same real field scale `β` after compensating known losses. Let `L` be the **detected LO photons per row per slot**, and let `V_e` be cumulative electronic difference-charge variance in electrons squared. Ideal balanced detection gives a mean difference of `2√L β Re z_m[i]` and a variance of `L + β² |z_m[i]|²`. For independent coherent slots, integrate their differences and divide by `2√L β`. Conditional on the fields, the row estimate obeys

```text
Var(ŷ_i) = K/(4β²) + Σ_m |z_m[i]|²/(4L) + V_e/(4Lβ²).
```

An end-of-integration reset contributes once to `V_e` if the charge stays on one node. Independently resetting each slot introduces `K` such variances. Continuous electronics noise, finite linear charge capacity, common-mode rejection and hold leakage also depend on the actual accumulator. The readout uses `NKL` detected LO photons per vector with uniform `L`. A passive equal-weight optical collector and one strong-LO read have the same `K/(4β²)` input-referred shot floor. Rejecting unwanted quadratures or optical bands before detection can improve the finite-LO term. The repurposed accumulating receiver needs 128 phase-referenced idler channels for a simultaneously read full comb. Splitting the read across physical lanes can add receivers. [Balanced count model used by the row-tile calculations](../models/multirow_energy.py)

For a flat weak SFG comparison, let `D_m` be the incident photons per unit data coordinate in slot `m`, `E_m` the *total in-guide pump energy in that slot*, `η_c` idler collection, and `κ` the small-signal photon-conversion slope per joule for a unit-norm matched row. Then `β_m² = η_c D_m κ E_m / ||h_m||²` in the model. Matching `β_m=β` and asking for strong-LO shot RMS `r` gives the following optimistic pump requirement.

```text
E_pump,total ≥ [K/(4 r² η_c κ)] Σ_m ||h_m||² / D_m .
```

At identical incident data brightness `D` on every use this reduces to `D η_c κ E_pump,total ≥ N/(4r²)`. An ideal one-row-at-a-time projector with unit rows, the same brightness and slope, and arbitrary positive and negative weights has that same requirement. The half-Fourier bank uses half as many visits and exchanges a single selected scalar per visit for all the in-band row partials. If gain and integration weight can vary by slot, Cauchy–Schwarz gives a lower strong-LO bound `E_pump,total ≥ (Σ_m ||h_m||/√D_m)²/(4 r² η_c κ)`. It is approached by assigning pump energy in proportion to `||h_m||/√D_m` and appropriately weighting the output charge or LO. For a structured matrix the pass norms can vary substantially.

For scale, assume 60,000 photons per unit tooth at the **external port**, 85% ingress transmission, 80% idler collection, 8% strong-LO shot RMS and the archived single-output slope `κ=0.008` per pJ. With lossless reuse of the same data on every pass, the equal-scale bound is **15.32 pJ of in-guide pump** for all 64 visits. Now split into two copies and use 32 successive visits per copy, with 0.2 dB data loss after each. Each slot sees `D_m = 60,000 × 0.85 × 10^(−0.02 j)/2`, with `j=0,…,31` on each copy. For diffuse weights and a fixed slot order, equal expected pump-norm contributions make the mean required pump **68.36 pJ**. At 25% wall-to-shaped-pump efficiency that is **273.45 pJ electrical for the pump alone**, or 16.69 fJ/MAC at this fixed port brightness. Raising `κ` fourfold at the actual packet duration quarters this pump term. Changing port brightness trades pump energy against input and output generation. These figures omit finite LO, clipping, depletion, charge integration, controls, additional routing and regeneration. They cannot be used as a total electrical estimate or a bound over all possible port brightnesses. [Single-output slope experiment](https://journals.aps.org/prresearch/supplemental/10.1103/PhysRevResearch.6.L022040/Frequency_bin_unitaries_supplement.pdf) · [Common component assumptions](../models/sfg_system.py)

At 10 fJ per useful real MAC the complete vector allowance is 163.84 pJ. At 64 encounters this permits **2.56 pJ per encounter on average, including all shared costs**. Matching the eight-guide row reader's conditional 7.59 fJ/MAC leaves **1.94 pJ per encounter**. A single guide processing 20 ps orthogonal packets has a guard-free ceiling of 0.78125 Gvector/s for this schedule. Sustaining 1 Gvector/s requires at least two guides plus a schedule for reading and accumulating the overlapping partials. The decisive measurements are the coherent transfer and residual data under full loading, the delivered pump energy, and the accumulated signed error for the *same programmed matrix* across all 64 passes. [Comparison with folded row readers](multipass-schedule.md)

## Phase matching over the full Hankel band

The 128 input teeth span 6.35 THz at 50 GHz pitch. A full Hankel visit also accepts 6.35 THz of output. For a uniform quasi-phase-matched guide the weak normalized power response is `sinc(u)²`, where `sinc(u)=sin(u)/u`. To first order in the offsets from the matched input and output centers,

```text
u = π (τ_ip δf_out − τ_sp δf_in)
τ_ip = L (n_group,idler − n_group,pump) / c
τ_sp = L (n_group,signal − n_group,pump) / c .
```

Keeping at least 90% of the central power slope at every corner of the accepted rectangle requires `|u| ≤ 0.559245` in its central lobe. For the full Hankel band this gives `|τ_sp| + |τ_ip| ≤ 56.1 fs`. At a **35 mm** length this permits a sum of absolute group-index mismatches of **0.000480**. At 10 mm it permits **0.00168**. The bound concerns amplitude flatness after coherent phase alignment. An uncompensated phase slope also rotates the recorded field. Higher-order dispersion and poling errors can reduce the usable band even when the first-order bound holds. Engineered, apodized or multiplexed gratings require their own joint transfer function. [First-order SFG mismatch, note 31](https://doi.org/10.1103/PRXQuantum.5.040329)

For a fixed output carrier, independently centering the phase match on a contiguous column stripe relaxes the signal–pump requirement. Additional selected outputs use the remaining mismatch allowance.

| Input columns per guide | Input span | Maximum signal–pump delay mismatch | Maximum absolute group-index mismatch at 35 mm |
|---:|---:|---:|---:|
| 128 | 6.35 THz | 56.1 fs | 0.000480 |
| 64 | 3.15 THz | 113 fs | 0.000968 |
| 16 | 0.75 THz | 475 fs | 0.00407 |
| 4 | 0.15 THz | 2.37 ps | 0.0203 |

The 35 mm projection experiment engineered matching between the input and pump group velocities. Its converted output passed through a 50 GHz filter. Testing the Hankel design requires the measured two-dimensional complex transfer across its full input and output spans at the intended brightness and packet duration. [Experimental waveguide and filter](https://journals.aps.org/prresearch/supplemental/10.1103/PhysRevResearch.6.L022040/Frequency_bin_unitaries_supplement.pdf)
