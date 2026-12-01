# Tests of normalized linear attention on a projected optical multiplier

The tests exercise the 128 × 128 type-II tile with two nonlinear guides, 132 native teeth, 24 GHz spacing and 66 visits per parity. Each key is a nonnegative 128-dimensional feature vector with four entries of 0.5. Each value is a random signed unit vector in a 127-dimensional output subspace. A perturbed cue replaces one of its four features, giving cosine 0.75 to its key. All stored values compete in each recall. We query each stored prefix after 32, 64 and 128 writes; the weak study also reaches 256. The digital and optical paths see identical pairs. [Type-II tile and earlier delta-rule results](../../tile-scaling-1k-2k/eight-rail-split/training-evaluation/README.md)

For normalized kernel linear attention, each step adds `vkᵀ` to the numerator and `k` to the normalizer. A fixed unit vector `a` orthogonal to every value encodes the denominator in the same output comb. Each write adds `(v + a/4) kᵀ` to the one optical matrix. A read on `q` yields the numerator in the value subspace and one quarter of the denominator along `a`. The factor was fixed before the experiment and accommodates the roughly five units of accumulated denominator expected at 128 random four-hot keys. Projection and final scalar division are ideal. Positive features and overlap with the queried key guarantee positive ideal denominators for these probes. Scores include the hardware error on the denominator and count nonpositive denominators. A learned sequence model can have different feature overlap, cancellations and denominator conditioning. [Linear attention recurrence](https://linear-transformers.com/)

The finite-window solver launches each unit-norm logical query with the archived factor of √128 and removes that fixed factor after readout. The four active query coordinates each have launched amplitude 5.66, so their peak-to-RMS ratio is higher than for the archive's dense random-input calibration. We preserve the sparse data at the same mean brightness. There is no input-specific rescaling or post-hoc fit to the digital answers.

The matched delta rule writes `(v − prediction) kᵀ` with unit learning rate and an ideal projection of the previous optical prediction into the same 127 value coordinates. Each algorithm has its own exact digital target. Top-1 tests stored item identity. Vector NRMSE against the digital result isolates implementation error. Vector NRMSE against the original value also includes the algorithm's intrinsic interference and attention's normalization. Multiple queries from one seed share a memory.

## Optical paths

- **Two-guide recurrent memory.** The weak experiment uses the calibrated type-II SFG-write and reciprocal DFG-read operator for the 0.35 mm and 0.75 mm cases. The shaped case scales each incoming value/error tooth by the archived fixed correction before SFG. The finite-window experiment uses the original 3-period nonlinear DFG read including stochastic guide, switch and amplifier terms. It writes synchronized weak SFG increments to both 66-slot pump banks and re-launches the corrected stored fields for subsequent reads. The gain trims use 20 independently generated matrices. The two independent test streams share one device model. The 0.158 ps registration, compensated return phase, exact input preparation, scalar division and perfect baseline retention are assumptions. Write SNR, packaging, gain drift and division power remain to be measured. [Model and data](loaded.json)
- **One DFG read after external exact state formation.** The archived compiler receives the exact augmented prefix matrix and supplies its pump masks. This checks the finite DFG read with the SFG update removed. It assumes high-precision external formation and storage of the matrix. [Loaded controls](loaded.json)
- **Two DFG reads from supplied prefix keys and values.** The first bank multiplies the query by the matrix of all prefix keys to form the attention scores. Its noisy restored optical field goes directly into the second bank, which holds the values plus the normalizer channel. The estimated numerator and denominator then use the same ideal division. All prefix matrices were supplied by the external compiler. This path avoids repeatedly modifying an accumulated optical state. It requires a way to store, encode or replay the original keys and values. For prefixes beyond the 128 score channels, additional blocks and a sum of their numerators and denominators are required. Regenerating all prefix matrices on every autoregressive step is an accuracy control, with a different cost from holding one recurrent state. [Two-stage calculation](prefix_replay.py) · [Per-prefix scores](prefix_replay.json)

## Retention

In a weak-field sensitivity, the previously stored fields lose the specified fraction once between writes. Both the numerator and the normalizer fade coherently. Uniform attenuation during a single fixed-memory read would cancel in the ratio. With continuous writes, fading reweights old content relative to recent content. At 256 writes, the unshaped 0.35 mm result gives 88.1% perturbed-cue top-1 under ideal retention, close to 88.7% digitally. At 0.995 field survival per association it gives 57.5%, and at 0.99 it gives 36.8%. The oldest quarter goes from 87.9% to 9.8% to 0%. The eight-stream output NRMSEs relative to the exact digital attention are 14.6%, 38.3% and 70.1%. This is coherent decay per association interval, separate from fresh write noise or individual Fourier visits. [Weak sweeps and episode-level records](weak.json)

## Finite-window results at 128 stored pairs

The table uses the perturbed cues and two independently generated streams of 128 queries each. The digital attention identified 98.83% of the entries and its NRMSE against the original value was 86.47%. A normalized attention output mixes several source values. Its correct numerical target is the digital mixture for each cue.

| Attention path | Top-1 | Output NRMSE against exact attention | Denominator NRMSE |
|---|---:|---:|---:|
| Optical state, 0.35 mm | 98.05% | 25.77% | 7.3% |
| Optical state, 0.75 mm | 92.19% | 53.25% | 15.9% |
| Optical state, 0.75 mm, shaped write | 98.05% | 23.76% | 9.7% |
| Exact external state, one 0.75 mm optical read | 98.83% | 18.18% | 8.4% |
| Two optical reads, supplied prefix, 0.35 mm | 89.84% | 27.12% | 7.0% |
| Two optical reads, supplied prefix, 0.75 mm | 90.62% | 23.60% | 5.4% |

All measured denominators in this sweep were positive. The 0.75 mm two-read prefix path's first stage alone had 16.7% relative error on the 128 score coordinates. At 32 pairs the same path identified all targets but its final vector RMS error was already 25.1%. Holding an externally accurate combined state and performing only the single read gave the highest fidelity here. Accounting for formation and retention of that state is essential to any system comparison. [Finite-window state paths](loaded.json) · [Two optical stages](prefix_replay.json)

On the same sparse keys, the exact unit-rate delta rule had a different digital baseline, 68.36% perturbed-cue recall. The 0.35 mm projection scored 67.97%, with 22.16% output NRMSE against its own digital reference. The 0.75 mm shaped case scored 67.19% with 20.03%. The choice of key distribution and write rule changes the zero-hardware-error task performance. [Paired delta results](loaded.json)

## Protecting the normalizer and mixing intermediate scores

Two distinct controls use an exact external denominator. The first divides the *same* joint optical read's estimated numerator by the exact `qᵀz`. All the observed optical denominators were positive, so replacing one positive divisor by another cannot affect the ordering of candidates within that query. The second changes the optical program to carry only `S`. It stores `z`, computes `qᵀz` and divides externally. Removing the normalizer from the optical mixer can change the physical numerator, including cross-talk and nonlinear load. Keeping the denominator in a protected optical path would require designing that path.

| Path on 128 entries, perturbed cues | Joint read top-1 | Joint read NRMSE | Same optical numerator, exact divisor NRMSE | Only numerator carried optically, exact divisor top-1 / NRMSE |
|---|---:|---:|---:|---:|
| 0.35 mm recurrent | 98.05% | 25.77% | 26.28% | 98.83% / 19.20% |
| 0.75 mm recurrent | 92.19% | 53.25% | 59.80% | 97.66% / 42.71% |
| 0.75 mm recurrent, shaped write | 98.05% | 23.76% | 23.94% | 98.83% / 17.18% |
| Two 0.75 mm DFG reads, direct scores | 90.62% | 23.60% | 23.41% | 91.80% / 21.58% |
| Two 0.75 mm DFG reads, fixed signed Walsh score basis | **98.83%** | **22.66%** | 22.86% | **98.83% / 21.53%** |

To mix intermediate scores, the first optical matrix is `R K`, and the second is `V_aug Rᵀ` for one fixed signed, normalized Walsh–Hadamard matrix `R` chosen independently of the prompts. The two masks implement exactly the original digital map because `Rᵀ R = I`. No extra optical mixing stage is used. The supply must support programmed combinations of the prompt's keys and values. At 0.75 mm, the two-stage joint path identified 253 of 256 targets after mixing, versus 232 of 256 in the directly addressed score basis. Its first-stage score-field NRMSE dropped from 16.7% to 15.0%. The final output remained 22.7% away from the matched digital output in RMS. The basis changes the analog representation and can substantially change ranking without giving an equally large improvement in vector fidelity. [Control code](denominator_control.py) · [Per-stream outputs](denominator_control.json)

## Reproduction

Use the repository NumPy/SciPy environment from this directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python attention_cell.py --model weak
python attention_cell.py --model loaded
python prefix_replay.py
python denominator_control.py
```
