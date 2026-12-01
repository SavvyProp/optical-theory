# An exact signed-real MVM in 64 masked Hankel visits

For any real 128 × 128 matrix, a shared nonlinear waveguide can apply **64 independently programmed Hankel factors to copies of the same input**. Coherently sum their outputs and read the signed field on all 128 teeth. This is an additive decomposition, so a data copy traverses one conversion to produce its partial result. A single fabricated guide can serve all the slots in time. The pump needs 255 complex teeth per visit. Each visit generates 128 partial dot products with shared anti-diagonal coefficients. The whole sequence completes 16,384 independent real MACs, or **256 dense-equivalent MACs per visit**. The model verifies every coefficient on several 128 × 128 targets. [Reproducible calculation](../models/hankel_fourier_sum.py)

The archive used a complete orthogonal set of Fourier phases on the input columns and one Hankel map per phase setting. At width 128 that scheme uses 128 slots and reconstructs the full complex output field. Signed-real data and a downstream quadrature receiver allow the same matrix to be encoded in 64 slots. The quadrature requirement and the loss when partial results are combined determine whether this helps the complete optical system. [Archived timing and Fourier construction](../archive/2026-11-25-mvm/notes/scattering_multipliers.md#coding-the-hankel-sum-in-one-shared-interleaver) · [Archived passive summation calculation](../archive/2026-11-25-mvm/notes/fwm_multiplier_choice.py)

## Coefficients and recovery

Let the even matrix dimension be $n$. Number input columns $c$ and output rows $j$ from 0 through $n-1$. A real-input Hankel mixer with pump $h$ produces the field $\sum_c h[j+c]x_c$. In slot $m=0,\ldots,n/2-1$, set the fixed column phases and pump coefficients to

$$
\theta_m=\frac{2\pi(m+1/2)}{n},\qquad d_m(c)=e^{i\theta_m c},\qquad
h_m[s]=\frac{2}{n}\sum_{\substack{0\le k<n\\0\le s-k<n}} W_{s-k,k}\,\overline{d_m(k)}.
$$

The half-bin offset puts positive and negative Fourier modes into conjugate pairs of distinct frequencies. Therefore

$$
\operatorname{Re}\sum_{m=0}^{n/2-1} d_m(c)\overline{d_m(k)}
=\frac{n}{2}\delta_{ck},\qquad
(Wx)_j=\operatorname{Re}\sum_{m,c} h_m[j+c]\,d_m(c)\,x_c.
$$

The mathematical zero padding of each anti-diagonal gives zero desired real field outside rows 0 through $n-1$ after combination. The combined imaginary field generally persists both inside and outside that band. A homodyne receiver can recover the desired quadrature and a comb writer can emit it as fresh signed amplitudes on the original grid.

The slot count is minimal **for these fixed column masks, one independent complex pump coefficient per anti-diagonal per slot, and a fixed real-quadrature output projection**. The central anti-diagonal contains $n$ independently programmable real entries. Across $K$ slots its $K$ complex coefficients can control at most $2K$ real directions. Thus $K\ge n/2$. Other hardware such as weight-dependent column masks or cascaded products gives a different representation.

The 64 pump packets contain $64\times255=16{,}320$ complex field settings compiled from 16,384 supplied real weights. If the source supplies ordinary matrix rows as frequency combs, it must reorganize the coefficients by anti-diagonal, phase them and Fourier-transform each zero-padded anti-diagonal. One straightforward compiler uses 255 transforms of length 128, retaining 64 bins from each. A full unpruned radix-two transform of that size has seven levels of 64 butterflies. Computing a matrix program once and replaying it amortizes this cost. Receiving a different matrix every vector requires a fresh compilation and weight delivery every vector. The shaped-pump input convention places this transformation upstream of the energy ledger.

## Optical implementation

For conjugating DFG or FWM, real input fields make the input conjugation immaterial. If a column mask is physically applied first, apply its conjugate before the conjugating mixer. Ordinary SFG uses the pump address equal to output frequency minus input frequency. With the data on its native ascending grid, place logical pump tooth $s$ at physical index $2n-2-s$ and read row $j$ at physical idler $2n-2-j$. The signed writer assigns those results back to the ascending data grid. A purely optical handoff must supply any required reordering. The FWM fixed reference additionally costs optical power.

The phase ramp need not modulate the circulating data. At pump address $s=j+c$, the input mask equals the product of a pump ramp $e^{i\theta_m s}$ and an idler ramp $e^{-i\theta_m j}$. Apply the first factor to pump tooth $s$ and the second to idler tooth $j$, then sum the idlers. This gives the same complex slot fields, including their off-band components. A receiver measuring every slot can supply the second ramp in its local oscillator phase. Passive optical fan-in before one read instead requires correct optical phase on each partial, or an equivalent delay network. Ramp delays for the half-offset plan at 50 GHz pitch run from 0.078 to 9.922 ps in 0.156 ps steps. Finite pulses, walk-off and array phase errors require an overlap and leakage check.

At 50 GHz data and output pitch the pump spans **12.7 THz**. The 382 possible raw idler frequencies span 19.05 THz and the 128 useful teeth span 6.35 THz. The waveguide needs adequate conversion for every selected input/output pair. Capturing every outer raw idler is unnecessary. A narrower phase-matching response changes both the energy fractions below and the target transfer and must be characterized. With 20 ps symbols, one time-shared guide doing 64 visits per vector has a guard-free ceiling of **0.78125 Gvector/s**. At 1 Gvector/s at least two concurrently operating guides are needed under this timing assumption. Shorter packets or a different grid need a new spectral-orthogonality calculation.

### Direct optical handoff

Consider a two-tooth swap and launch a unit field on the first tooth. Grant ideal translation from the SFG band, tooth ordering, timing and calibrated field gain. The half-slot compiler delivers $(0, 1-i)$ on the selected teeth. Its real quadrature is the correct signed answer $(0,1)$. Feeding both quadratures straight into a second identical SFG swap gives $(2,0)$, while two ideal swaps give $(1,0)$. An ideal signed receiver and writer at each stage recovers the intended swap. That is an optical-to-electrical-to-optical path.

The full $N$-slot Fourier construction cancels the unwanted quadrature in the ideal field sum. It returns $(1,0)$ after both swaps with the same assumed optical alignment. Its carrier translation, native field brightness, coherent accumulation, noise and complete-stage energy still require a physical budget. Run `python3 models/hankel_fourier_sum.py --size 2` to reproduce both raw-field checks. [Two-stage basis calculation](../models/hankel_fourier_sum.py)

## Where the generated power goes

Use a flat weak converter, a common conversion coefficient, equal-energy isotropic signed inputs and no excess loss. Let $\ell_s$ be the number of desired entries on anti-diagonal $s$. Summed over slots, the fraction of generated idler power in the 128 selected frequencies **before temporal combination** is

$$
F_{\rm band}=\frac{\sum_{j,c}\ell_{j+c}|W_{jc}|^2}{n\lVert W\rVert_F^2}.
$$

Each pump frequency has $n$ possible input interactions and $\ell_s$ of them land in the selected band. Parseval's identity gives $\sum_m |h_m[s]|^2=(2/n)\sum_c |W_{s-c,c}|^2$ with invalid entries padded by zero. A dense matrix with exchangeable squared entries has expected fraction $(2n^2+1)/(3n^2)$. Band retention depends strongly on the matrix. The program runs the full linear convolutions on all 128 basis inputs to check both the matrix and the power balance.

| 128 × 128 test matrix | Relative real-field basis error, including outer bins | Slot idler power inside desired band | In-band imaginary / desired field RMS after sum |
|---|---:|---:|---:|
| Dense signed, unit-norm rows | 9.12 × 10⁻¹⁵ | 66.88% | 0.982 |
| Identity | 9.07 × 10⁻¹⁵ | 50.00% | 0.981 |
| Tooth reversal | 5.38 × 10⁻¹⁵ | 100.00% | 1.000 |
| Repeated positive rows, rank one | 5.87 × 10⁻¹⁵ | 66.67% | 0.707 |
| Only the top-left coefficient lit | 7.88 × 10⁻¹⁵ | 0.78% | 0.000 |

At width 128 the total programmed squared pump norm is $(2/128)\lVert W\rVert_F^2$ for the 64-slot plan and $(1/128)\lVert W\rVert_F^2$ for the full Fourier plan. In the ideal equal-split system, the field coefficients for input replication and passive output fan-in are each $1/\sqrt{K}$. With the same total delivered shaped pump energy, scale all pumps by the inverse square root of their total norm squared. The resulting desired field is then proportional to $Wx/(K\sqrt{\sum_m\lVert h_m\rVert_2^2})$. Halving the slot count gives **twice the desired field power** at the same total data and pump energies. It also leaves unused imaginary light. Across the entire raw family its squared field norm after summation equals the desired real squared norm for isotropic input. Even an ideal waveguide at this comparison point must extract the real part.

There is a further loss common to both designs. Before coherent fan-in, the total raw idler energy under isotropic illumination is proportional to $n\sum_m\lVert h_m\rVert_2^2$. The desired field power in the output of an ideal $K$-way passive summer is proportional to $\lVert W\rVert_F^2/K$, omitting identical input-split and optical conversion factors in this ratio. **Only 1/128 (0.78125%) of that raw idler energy appears in the desired real field of the final packet**, for both the 64-slot and 128-slot plans. The large fraction of light in the right *frequencies* during individual interactions does not itself imply high delivered energy efficiency.

For these compiled pumps the ideal equal-weight sum already gives the largest uniform exact gain possible with a fixed passive linear decoder, even if that decoder can mix every generated frequency and time slot. To see the constraint on any output row $j$, program only $W_{j,c}=1$ and illuminate only $x_c=1$. All generated idler energy then occupies a single frequency $j$ with the same corrected field in all $K$ slots. The normalized equal-weight sum collects that entire field in the target row. A passive device cannot increase its amplitude further. This proof uses a fixed decoder, a common gain across all supplied programs, the stated pump normalization and access to the idlers. A different pump code or a matrix-programmed joint optical transform requires its own collection calculation.

An alternative serial read can circulate the residual data with new pumps and integrate signed homodyne currents from successive idler packets before writing a fresh comb. The passive output-sum ratio above applies to the optical fan-in design. Pricing charge accumulation instead requires the reference energy and receiver noise for 64 observations per output, the data loss and depletion over 64 visits, and the stability of the integration and final writer. The compiled coefficients may also have unequal energies and high peak amplitudes. The **163.84 pJ/vector** target allows an average **2.56 pJ per visit including all system rails**. This calculation establishes the real-matrix representation and its ideal optical tradeoffs. A wall-plug energy figure needs measured conversion, pump shaping and delivery, data routing, signed output extraction, clocking and restoration on the input grid. [Charge accumulation and optical pump bounds](hankel-accumulation.md)

## A matched system comparison with 127 pump teeth

Divide the 128-square target into four 64-square tiles. Keep the idler field inside the mixer sequence for all 32 masked visits of each tile. This allows successive pump interactions to add to the same field and introduces backconversion, phase error and idler loss. The converter simulation includes finite band gates, registered partial collection, input and output light, signed detection and two pilot monitors per guide. Each guide receives 127 pump teeth spanning 6.30 THz. The two column strips use different pump center frequencies, covering a 9.50 THz union across their two sources. The separate idler phase pilots bracket the raw idler band. A two-row SFG reader in the comparison uses 129 pump teeth across 6.40 THz. Both points use fresh native-complex pumps, a 50 GHz port grid, 1 Gvector/s, the same 4× conversion-slope assumption for a 20 ps Fourier period, and signed ±3 port headroom. The Hankel ledger charges the extra energy in its guard interval. Each model retains its stated component assumptions. [Matched configurations and outputs](../results/mvm-refinement/paired-tuning.json)

| Tuning-panel result | Coherently accumulated Hankel tiles | Two-row straight SFG reader |
|---|---:|---:|
| Electrical energy, largest of eight common tuning programs | 9.84 fJ/MAC | 9.63 fJ/MAC |
| Electrical energy, largest after targeted full-rank tests | 10.31 fJ/MAC | 9.63 fJ/MAC |
| Field RMS on the same dense matrix | 9.17% | 10.00% |
| Largest in-range structured field RMS on the eight common programs | 51.4% | 54.4% |
| Largest field RMS on four full-rank probes close to rank one | 57.6% | 54.3% |
| Field RMS on four dense orthogonal maps with a sign-matched input | 8.8–10.1% | 9.9–22.9% |
| Fabricated nonlinear guides | 32 | 32 |
| Traversals per completed vector | 128 | 64 |
| Useful dense MACs per traversal | 128 | 256 |
| Signal receivers plus balanced phase monitors | 128 + 64 | 64 + 0 |
| In-flight analog hold cells | 128 | 614 |

The Hankel program costs 9.78 fJ/MAC on its nominal dense sample and at most 9.84 across this tuning panel. On that panel its worst in-range result came from a singular matrix with repeated signed rows and one zero row. An additional set uses an ordinary full-rank dense perturbation of each sign-coded rank-one matrix. Every row has unit norm, the four matrix condition numbers range from about 1,890 to 29,900, and the ideal output magnitude stays below 1.02. The full-rank target aligned to the Golay code costs **10.31 fJ/MAC** and gives **57.6% field RMS** in the Hankel system. Doubling the propagation grid changes its unfitted field by 0.020% of target RMS. On the equal-guide row reader’s own code-aligned full-rank probe, refining the propagation changes the field by 0.39% of target RMS. The in-band output and pump guard have different energies for different matrix programs. A separate test uses dense orthogonal targets constructed to return fields exactly ±1 on four sign-matched inputs. The Hankel system gives 8.8–10.1% error on those tests. Bright aligned data also exceeds the finite writer range in both systems. At 9.84 fJ/MAC on the original panel about 2.64 pJ/vector remains until the energy limit, while the Golay-aligned full-rank program already exceeds it. The four tiled programs require $4\times32\times127$ complex pump settings. If a separate upstream writer charges for every real and imaginary setting, the remaining budget permits about 0.081 fJ per real setting. The source boundary assumes precompiled pump fields. The energy figures and field errors are simulations at a conditional hardware operating point. [Performance data and per-target errors](../results/mvm-refinement/paired-tuning.json)

Changing only the tiled compiler to its exact loss-weighted solution gives 9.77 fJ/MAC nominal and 9.15% dense RMS. Its hardest full-rank near-cancellation case gives 52.6% RMS and the maximum program energy rises to 10.32 fJ/MAC. Over the same 4×, 20 ps, 1 Gvector/s regime, a 128-tooth full-width circular fold uses 16 guides and 64 visits. It estimates 9.80 fJ/MAC nominal, 10.76% common dense RMS, and 106.9% field RMS on its hardest full-rank near-cancellation program. Its largest tested program costs 10.20 fJ/MAC. This narrower pump needs a phase-correct, two-band receiver. [Same-regime compiler and cyclic-fold controls](../results/mvm-refinement/paired-tuning.json)

```sh
OPENBLAS_NUM_THREADS=1 python3 models/hankel_fourier_sum.py
OPENBLAS_NUM_THREADS=1 python3 models/refinement_shortlist.py --compare-configs results/mvm-refinement/paired-configs.json
```

## A 256-coordinate MVM with up to 516 complex pump teeth

A single full-output Hankel pass uses 511 teeth to evaluate all 65,536 product contributions of a 256 × 256 Hankel matrix. A given pump coefficient applies to every entry on one anti-diagonal. For a target that already has this structure, the output of the first pass completes the requested MVM. Arbitrary dense targets require additional independent weights. The following calculation extends the earlier 128-coordinate trials. It counts ideal weak-conversion operations and leaves the 256-coordinate energy and precision open.

| Arbitrary signed-real matrix encoding | Complex pump teeth per visit | Visits | Useful dense MACs per visit |
|---|---:|---:|---:|
| Full-output Hankel with the fixed Fourier masks | 511 | 128 | 512 |
| Two interleaved circular-convolution programs | 512 | 64 | 1,024 |
| Four directly encoded real rows | 514 | 64 | 1,024 |

In the ordinary fixed-mask construction the central anti-diagonal contains 256 independent real weights. One complex coefficient per pass provides two real settings on that diagonal, requiring 128 passes. The circular construction uses just 256 pump teeth per program, by collecting and coherently folding the two raw idler bands. Putting one program on even pump teeth and the other on odd teeth executes two masks in one visit. The data teeth occupy even addresses, so each sum-frequency idler retains its pump program's parity. Each branch gets its own readout phases. The four-row comparator uses the same data lattice and resolves four selected signed outputs per visit.

For example, a 25 GHz native data grid and 12.5 GHz pump grid give pump spans of 6.3875 THz for the interleaved circular design and 6.4125 THz for the row reader. The circular design generates 1,022 raw idler bins spanning 12.7625 THz across the two parities. The ordinary 511-tooth Hankel on this same native data grid spends 12.75 THz on its pump. Retaining the original 50 GHz data spacing doubles these spans. Input/output grid, accepted idler bandwidth, resolved pump settings, delivered power and precision all enter a physical comparison.

For an exact arbitrary real target with weight programming confined to one complex 516-tooth pump per visit, the number of independent settings gives a lower bound of ⌈65,536 / (2 × 516)⌉ = 64 visits. Matrix-dependent controls elsewhere change that bound. Direct convolution of all 256 basis inputs on a seeded dense target gave relative matrix errors of 1.47 × 10⁻¹⁴, 2.57 × 10⁻¹⁴ and 2.68 × 10⁻¹⁶ for the three rows of the table. [Equal-capacity basis calculation](../models/equal_comb_capacity.py)

### Optical cost of operating two circular programs at once

The tooth-budget search simulates both programs in one depleted SFG interaction. With 256 input teeth at 25 GHz, the data occupy the even addresses of a 12.5 GHz working grid. Successive pairs of Fourier masks occupy even and odd pump addresses. The two generated idler parities remain distinct in weak conversion. Higher-order mixing and broadening are included in the propagated field. Coherent accumulation advances the stored idler by one sample-group per visit. A programmed phase correction on the odd pump cancels the extra carrier phase acquired by that parity. The archived phase drift, passive loss, finite-window filtering and optional pilot-lock assumptions also apply.

The signal receiver combines at most four physical idler teeth per logical output. For a vector of four raw complex fields, one signed homodyne measurement uses a unit-norm LO mode, giving one half of their algebraic signed field sum. The three orthogonal optical modes contribute to the photon shot noise measured by the balanced receiver. The source budget includes the resulting factor of four in useful power and three relative LO phase settings per receiver. Across a 256-wide tile this gives 512 addressed pump frequencies, 1,022 raw idler frequencies and a broad 12.7625 THz idler acceptance requirement. Every fresh matrix needs 65,536 independently supplied real pump settings across its 64 visits.

Tiled variants can give all guides the same pump center by observing each shifted idler strip locally. Their charge sums require repeated reference photons, physical local signed receivers, finite reset and per-observation electronics noise, and electrical routing and frame storage before native output modulation. The capped source tooth union is then the set of frequencies in one tile program. Distinct, simultaneous weight programs on different guides still have separate field controls and optical energy charges.

The model uses the loaded useful SFG slope at the actual packet duration, a fixed timing/phase realization per panel, one independent factory calibration matrix and a bounded unit-scale input. Loss and gain are conditional hypotheses. Its all-basis check reconstructs all 65,536 coefficients through the finite temporal window in the weak-conversion limit. The nonlinear field and noisy regenerated comb are evaluated separately. [Tooth-constrained SFG model and all-basis verifier](../models/capacity_hankel.py)

To replay the 127-tooth common-center design on 8 matrices × 12 probes and the independently noisy structured tests, run the command below. The second reporting seed is 8952071. Adding `--weight-bits 12 --quantizer fixed` tests uniform independently quantized pump quadratures, including loss pre-emphasis at the optically driven port.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 models/capacity_hankel.py --trial-id 99f61dc937141313 --seed 7819063
```
