# Area and associative recall of the trainable 128 × 128 multiplier

Two 0.35 mm type-II guides that alternate between DFG reads and SFG writes give a **35.12 mm²** packed optical-site estimate for one trainable 128 × 128 cell. Allowing separate delay spools and 80% packing gives **46.84 mm²**. With a finite-window noisy DFG read and synchronized weak SFG write, the cell retrieved the correct value for **96.9% of 128 random associations** from their exact keys and **85.9%** from perturbed keys. The digital control scored **97.3%** and **86.3%** on the same two streams. These are identification scores. Reproducing the full analog value is harder, and physical write noise and long-term field retention require measurements. [Circuit](../../../../design/eight-rail-training/cell-128.svg) · [Write branch](../../../../design/eight-rail-training/cell-update.svg) · [Area ledger](area.json) · [Type-II associative recall](type_ii_association.json)

## On-chip area

| Native MVM | Length per matrix guide | Separate-return DFG read | DFG read and SFG write, packed | Independent spools, 80% fill |
|---|---:|---:|---:|---:|
| 128 × 128 | 0.35 mm | 29.59 mm² | 35.12 mm² | 46.84 mm² |
| 128 × 128 | 0.75 mm | 29.75 mm² | 35.29 mm² | 47.05 mm² |
| 128 × 128 | 5 mm reference | 31.50 mm² | 37.03 mm² | 49.22 mm² |
| 1024 × 1024, 8 rails | 0.35 mm | 1,064 mm² | 1,341 mm² | 2,005 mm² |
| 1024 × 1024, 8 rails | 0.75 mm | 1,075 mm² | 1,352 mm² | 2,018 mm² |
| 1024 × 1024, 8 rails | 5 mm reference | 1,187 mm² | 1,464 mm² | 2,157 mm² |

The 0.75 mm single cell allocates **18.5 mm² to switch sites**. Six 9 × 0.25 mm fast Mach–Zehnders cover loading, release, guard and shutter. Five 4 × 0.25 mm frame switches cover the two read/error selectors, the two pump read/write selectors and selection of live or replayed input. The two matrix guides consume 0.375 mm² together, the 6.5 mm output OPA occupies 1.625 mm² before its couplers, and the four native return paths reserve 3.50 mm² of passive delay area. The full ledger includes the shared error splitter, input interleaver, optical sum, filters, phase trims, routes and ten chip-side fiber landings. The 200 ps timing budget leaves 8.70 mm equivalent passive length in the partial-result lap, after components and an access allowance. Shortening the active guides returns length to both recirculating paths. [Component counts and timing](area.json) · [Calculation](area.py)

The 64-cell array shares eight sets of input optics and eight output restorers. Its 128 matrix guides serve both phases. The earlier **773.42 mm²** estimate used a common modal return and priced inference. Introducing separate returns in the 0.75 mm case accounts for the increase to 1,074.55 mm². Adding training then costs another 277.32 mm². The estimated area includes optical sites and chip-side access for external replay, storage and replenishment. Fiber coils, external replay and write conditioning, the source of the prepared error comb, RF driver ASICs, package and pads sit outside the estimate. With the four optional in-loop SOAs populated, the packed cell becomes **37.99 mm²** at 0.35 mm or **38.15 mm²** at 0.75 mm. The entire eight-rail array, with 256 loop SOAs, becomes **1,525 mm²** or **1,535 mm²** respectively. These options replace passive delay length and require a new loop noise and stability analysis. The fill sensitivity is a placement allowance. A process design kit, routed optical/RF layout and packaged timing have yet to close. [Original held-out array](../rf9-selected-heldout-L2.json) · [Area assumptions](area.json)

## How faithfully does a read reproduce the write?

For the type-II guide drawn on the update sheet, we used the archived group indices for the two native polarizations and the pump. They come from the modeled cross-section of a fabricated 4 mm device whose type-II SFG spectrum was measured near 1542/771 nm. The 0.35 and 0.75 mm lengths are extrapolations with a centered uniform grating. The simulator applies the spectral acceptance to the SFG write and again to a reciprocal weak DFG read. It uses 132 teeth at 24 GHz, the signed-real native code and one gain calibration per parity. The default comparison assumes fully compensated phase on both returns, synchronized pulses, adequate optical gain and exact retention. [Kumar et al.](https://www.frontiersin.org/journals/photonics/articles/10.3389/fphot.2022.951949/full) · [Archived type-II card](../../../spatial-awgr-4h/material/aperture.py) · [Type-II calculation](type_ii.py)

| Type-II configuration | SFG-only field error, uniform frequency pairs | Effective write then DFG read, relative matrix error |
|---|---:|---:|
| 5 mm reference, scalar trim | 94.2% | 91.1% |
| 0.75 mm, scalar trim | 22.0% | 37.7% |
| 0.35 mm, scalar trim | 4.7% | 9.2% |
| 0.75 mm, fixed spectral shaping on supplied error comb | — | 7.0% |

The second column weights tooth pairs uniformly and calibrates the write alone. The third compares the full decoded matrix change to the desired rank-one update across 48 independent Gaussian key–error pairs. At fixed input powers the 0.35 mm guide has 22% of the 0.75 mm guide’s peak weak-conversion power per interaction. The alternative 0.75 mm design weights each error tooth once before the common splitter. The shape follows the modeled spectral acceptance and is fixed across keys and visits. It requires 14.3 dB of spectral power range and 4.86× the mean error-comb power for a flat input spectrum at equal central normalization. The area figures assume the comb arrives prepared. Any on-chip shaper would add area. Both options need an absolute photon, gain and noise budget. [Per-length and input-shaping results](type_ii.json)

At 0.35 mm, a separate sensitivity adds only a quadratic signal-loop phase error, with the partial-result loop flat. Edge-to-center errors of 10, 25 and 50 mrad per lap give effective matrix errors of 9.5%, 15.7% and 40.9%. A single carrier phase trim cannot remove that spectral curvature. [Return-phase sweep](type_ii.json)

A finite-window check also ran the type-II forward read with absolute conversion, the 43 dB/6.5 mm output OPA and four independently programmed dense matrices. At 0.75 mm, decoded clean-output error was 14.3–17.8%. At 0.35 mm it was 17.2–21.9%. The 4 and 5 mm versions encountered near-zero spectral acceptance and the full-dense compiler rejected all four matrices at each length. Their weak-model association scores below illustrate the consequence of those holes. They do not qualify those lengths as arbitrary-dense multipliers. [Material-specific readback](type_ii_read.json)

## Associative recall with the finite-window type-II cell

A follow-up separates repeated storage disturbance from the combined write/read error measured here. It evaluates both error sources in normalized linear attention, including a trained next-character model and a two-bank DFG key/value replay. [Recurrent field and multiplication tolerances](../../../recurrent-error-tolerance/README.md)

For each unit key `x` and target `v`, the current optical read supplies the prediction. The learner forms the signed error `g = prediction − v` and changes the weights by `−g xᵀ`. It writes an increment to all 66 Fourier slots of the two pump banks using the saved key and error. Each subsequent read uses those updated optical fields. The two branches have fixed gains calibrated on 20 separate matrices and a fixed 0.158 ps input alignment. Each optical prediction uses three full word periods with stochastic read and output-OPA noise. The digital learner updates on its own residual for the identical key/value sequence. [Simulation and assumptions](type_ii_association.py) · [TTT layer formulation](https://proceedings.mlr.press/v267/sun25h.html)

| Configuration at 128 random associations | Exact-key top-1 | Top-1 with a cue at cosine 0.70 | Exact-key value-vector NRMSE |
|---|---:|---:|---:|
| Digital delta rule | 97.3% | 86.3% | 77.0% |
| 0.35 mm type-II, scalar trim | 96.9% | 85.9% | 79.8% |
| 0.75 mm type-II, scalar trim | 93.8% | 82.0% | 93.3% |
| 0.75 mm type-II, shaped error comb | 97.3% | 85.9% | 79.3% |

Top-1 means the returned vector has greatest inner product with the correct value among all 128 candidates. Each percentage uses 256 queries across two independent memory streams on one modeled device. At 64 stored items, both digital and 0.35 mm reached 100% exact-key and 99.2% perturbed-key recall. At 128, interference between random keys raises the value-vector error even in the exact digital learner. The simulation assumes ideal formation of the residual, synchronized weak SFG, coherent storage of the complete updated pumps, fully compensated return paths, and replenishment of the output-amplifier pump for each read. Its absolute write power and physical SFG noise remain uncalibrated. [Results by load and seed](type_ii_association.json)

An orthogonal-key control removes interference between writes. The digital learner then reproduces every exact-key value to numerical precision. Every optical option still identifies all 128 associations in both streams, but exact-key value-vector NRMSE is **19.5% at 0.35 mm**, **43.6% at 0.75 mm**, and **17.4% at 0.75 mm with static shaping of the incoming error comb**. This is the error after writing, storing and optically retrieving the association under the stated retention assumption. [Finite-window orthogonal control](type_ii_association_orthogonal.json)

## Memory sweeps in the weak-conversion model

Each real unit-length key arrives with a unit-length target value. The cell predicts the value from its current state and updates using its own signed residual, with learning rate one. After the final write it is queried against all stored values. Top-1 means that the correct target vector has the highest inner product with the returned vector. The perturbed cue has cosine 0.70 to its key. Results below average 12 independent episodes of 128 random associations. Chance is 0.78%. The optical cases add independent Gaussian noise with RMS norm 10% of a unit value on each prediction and query. This is a sensitivity assumption. The archived 10.28% full-field figure came from a different forward array test. [Recall protocol and controls](recall.py) · [Model assumptions and episode ranges](recall.json) · [TTT layer formulation](https://proceedings.mlr.press/v267/sun25h.html)

| Configuration | Exact cue, top-1 | Perturbed cue, top-1 | Exact cue, value-vector NRMSE |
|---|---:|---:|---:|
| Digital delta rule, clean | 98.0% | 87.4% | 77.1% |
| Digital delta rule, same read floor | 98.1% | 86.9% | 78.3% |
| 5 mm type-II, scalar trim | 66.7% | 40.0% | 96.5% |
| 0.75 mm type-II, scalar trim | 97.7% | 86.5% | 81.9% |
| 0.35 mm type-II, scalar trim | 98.2% | 87.1% | 78.6% |
| 0.75 mm type-II, shaped error comb | 98.1% | 87.2% | 78.2% |

The 0.35 mm exact-cue top-1 score varied from 96.3% to 99.2% between the 10th and 90th episode percentiles. Random keys interfere even in the digital learner. Orthogonal keys isolate the optical contribution. All 128 targets were identified, but exact-cue value-vector NRMSE was **39.9%** for the 0.75 mm scalar case, **16.8%** at 0.35 mm, and **15.0%** with 0.75 mm and a shaped error comb. The 0.35 mm design also correctly retrieved all 64 replacement values when their stale values stayed in the 128-candidate dictionary. These are tests of a TTT-linear squared-loss memory. A full network includes other operations and a backward multiply for an input gradient when needed. [Type-II retrieval and replacement](type_ii.json) · [Independent intermodal control](recall.json)

## Scaling the memory association to 1024 × 1024

Three independent 2,048-write streams exercised the full eight-rail matrix with 64 independently updated blocks. The test used the unshaped 0.35 mm type-II write/read response in each block. It assumed ideal coherent addition across rails, no additional read or write noise, ideal retention and a common device response. Each digital and optical state generated its own error. At 1,024 stored random pairs both systems identified **100%** of targets with exact keys and with cues at cosine 0.70. For the perturbed cues, the returned values had **92.9% optical versus 92.8% digital vector NRMSE**. At twice that load, perturbed-cue top-1 fell to **85.6% optical and 85.1% digital**. This tests the block representation and interference at scale. The noisy, finite-window simulation above covers one physical cell. [Full-array results](full_array_recall.json) · [Independent block write and direct numerical check](full_array_recall.py)

## Finite-window update readback

In a separate one-rail transfer check, a DFG solver propagated three complete word periods, including RF switching and nonlinear terminal restoration, after a known positive or negative rank-one change in the resident pump. A clean-output central difference compared the resulting change to the requested update. The test used one projected scalar-physics device with a 41 dB, 9 mm output OPA, four dense matrices, four same-key tests and 48 independent probes. The constants were calibrated on 20 other matrices. Simple scalar trims gave 61.1% same-key / 76.6% independent-probe error. Registering the saved input to the interleaver clock with an additional fixed 0.158 ps delay reduced the errors to **15.8% / 21.5%**. Preconditioning the incoming error comb for the read filter reduced them further to **8.2% / 16.6%**. These changes were written directly to the pump arrays. The 0.158 ps is a fixed alignment, distinct from the 0.316 ps per-visit ramp and the packet guard. [Differential solver and held-out results](write_model_loaded.json)

## Timing, retention and weak updates

- **Packet overlap.** A physical delay of 0.31566 ps per visit slips the saved input by 20.52 ps by the last of 66 visits. With a single unguarded 41.67 ps word, the isolated, flat-guide write test gave **46.0% matrix error**. A cyclic extension of the saved input of at least 20.52 ps, or equivalent synchronized phase-ramped replay, preserves the full overlap in this model. The area ledger includes chip-side replay and guard access. [Finite-word calculation](write_model.py) · [Window sweep](write_model.json)
- **Return phase.** The arms on the drawing have no measured dispersion curves. In a separate 0.75 mm same-polarization TE₀/TE₁ proxy, applying the archived common-return phase with only scalar trim produced 84.2% update error and **60.3%** perturbed-cue top-1 at load 128. Visit-dependent phase compensation on both replayed inputs gave 18.7% and **88.9%**, respectively. That compensation adds a wavelength- and visit-dependent replay requirement. The previous full-array run with this intermodal material hit the programmed pump ceiling. It cannot certify the power or precision of the type-II training circuit. [Optical transfer](write_model.json) · [Retrieval](recall.json) · [Archived peak-limit result](../material/loaded-L2.json)
- **Retention.** With 0.35 mm type-II guides, retaining 99.5% of the previous field per effective association interval lowered exact-cue top-1 from 98.2% to **89.8%**, and the oldest quarter to **64.3%**. In a separate stale-template control with the archive's feedback coefficient of 0.742, orthogonal-key top-1 fell to **11.3%**. An isolated update retains 90% of its amplitude across 128 equal intervals only if the field survival per interval is at least **0.999177** (0.00715 dB net loss). Return events per association depend on scheduling. The 66 Fourier visits address 66 different packets. [Type-II retention](type_ii.json) · [Stale-template control](recall.json) · [Pump feedback](../../../spatial-awgr-4h/fabric/banked_star.py)
- **Write noise.** In a separate eight-episode weak-model sweep, independent complex field noise entered every active pump tooth, parity and Fourier slot at each write. Its strength σ is the RMS Frobenius norm of the added effective matrix error for a unit-norm key/error outer product. With a 10% read floor, moving σ from zero to 0.10 to 0.20 raised orthogonal-key exact-value NRMSE from **16.8% to 18.3% to 22.1%**. The correct target still ranked first in all three cases. The tolerated field noise depends on the required analog accuracy, its correlation across visits and the actual gain and retention. [Write-noise sweep and normalization](write_noise_recall.json)
- **Small corrections.** In the phase-compensated intermodal control, a 10% absolute read floor made a true 3%-of-prediction residual **3.17× larger** after one update. A 30% residual fell to about one third. This sets a different limit from successful top-1 retrieval. [Residual tests](recall-residual.json)

The experiment that would discriminate between these projections is to measure the complex change in the read matrix before and after a known rank-one write on one poled guide and its fiber bank. Sweep the return count and error amplitude, including a zero-error write. This reveals per-tooth gain, accumulated phase and the smallest update the memory preserves. A trained-model accuracy or training fJ/MAC claim requires those quantities.

## Reproduction

Run the commands below from this directory in the repository’s NumPy/SciPy environment. The JSON files retain the operating points and seed identifiers.

```sh
export OPENBLAS_NUM_THREADS=1
python area.py
python write_model.py
python recall.py
python recall_residual.py
python type_ii.py
python write_model_loaded.py
python loaded_recall.py
python loaded_recall.py --task orthogonal --settings digital nominal_scalar registered_scalar_noisy --output loaded_recall_orthogonal.json
python type_ii_read.py
python type_ii_association.py
python type_ii_association.py --task orthogonal
python full_array_recall.py
python write_noise_recall.py
```
