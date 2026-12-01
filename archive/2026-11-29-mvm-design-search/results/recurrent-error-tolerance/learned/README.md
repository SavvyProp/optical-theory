# Next-character prediction with a trained linear-attention network

Two independently trained 42,818-parameter models predicted the next character in English Python docstrings. Across 128-token contexts, **15% field noise added independently to the carried state every token raised character perplexity by 56.6%**. A single 15% perturbation on each cached key and value plus 16% noise in the two attention matrix products raised it by **0.9%** with ideal dense projections. Extending the 16% noise to every learned projection increased the penalty to **13.4%**. These are architecture- and workload-specific numerical results. [Per-model data](next_character.json) · [Runnable model](next_character.py)

## Held-out results

| At inference | RMS per affected operation | Character perplexity increase |
|---|---:|---:|
| Ideal network | 0% | Baseline 12.70 perplexity |
| Repeated noise on the previous state | 3% / 5% / 6% / 7% / 10% / 15% | 0.68% / 2.85% / 4.67% / 6.96% / 17.19% / 56.58% |
| Repeated noise on the KV matrix S, protected normalizer z | 15% | 2.95% |
| Repeated noise on the normalizer z, protected KV matrix S | 15% | 51.08% |
| Noise on just the new outer product and normalizer increment | 16% | 0.78% |
| Perturbed copy of the entire current state at query time, with clean state retained | 15% | 1.95% |
| Both products in an explicit causal KV scan | 10% / 16% | 0.14% / 0.36% |
| Fixed one-time write error on each stored K,V, followed by two noisy products | 15% fields, 16% products | 0.90% |
| Every dense projection, independent noise on each use | 10% / 16% | 4.85% / 12.74% |
| Every dense projection, one fixed mixing error per device and product | 10% / 16% | 4.49% / 12.05% |
| Every dense projection and both products in an explicit KV scan | 10% / 16% | 4.72% / 12.67% |
| Every dense projection and both KV products, plus one-time 15% K,V error | 16% products | 13.45% |
| Carry with exact restoration every 4 or 8 tokens | 15% | 2.02% / 4.56% |
| Full history disabled in both layers | — | 17.97% |

Each percentage is relative to the clean prediction on identical test positions and training seed. We average the two seeds' cross-entropy differences, then exponentiate. The 15%-carry increases were 46.0% and 68.0% individually. For an illustrative 5%-perplexity limit, 6% RMS carry noise passed on average and failed for one seed. **5% was the largest tested level passing on both seeds**. The last 32 tokens of the 128-token sequences crossed the averaged limit between 5% and 6% carry noise. At 15% carry noise the average penalty was 13.82% in the first 32 positions and 121.29% in the last 32. Mean next-character top-1 accuracy dropped from 27.25% clean to 21.69% at 15% repeated carry noise, and to 24.69% under 16% noise on every dense projection. The 15%-KV-write/16%-attention-product scan reached 27.16% with ideal projections. [Position slices and individual seeds](next_character.json)

The normalizer accounts for much of the recurrent sensitivity on this task. Protecting the eight numbers in z per head while allowing 15% noise on the 8 × 16 carried matrix S kept the mean perplexity increase below 3%. Corrupting just z at 15% produced 9,960 denominators below the numerical floor across 294,912 head-token evaluations, compared with zero when just S was corrupted. This control relies on a separate, accurately maintained positive normalizer at every layer and head. A different feature map, normalization circuit, or reliance on exact stored values can change the result. [State ablations](next_character.json)

### Finite normalizer noise

With the KV matrix exposed to 15% RMS error on every token, a partially protected normalizer also helped. Noise on S and z was independent with each tensor setting its own RMS reference. Below, every entry is the percentage increase in character perplexity from the matched clean baseline.

| Normalizer z RMS per token | S and z noise only | Last 32 positions, S and z noise only | Plus 10% noise on attention read | Plus 10% noise on all dense projections |
|---:|---:|---:|---:|---:|
| 3% | 3.99% | 6.75% | 4.54% | 8.76% |
| 5% | 6.29% | 10.73% | 7.12% | 11.23% |
| 7% | 10.08% | 17.71% | — | — |
| 10% | 20.03% | 36.57% | — | — |

At 3% normalizer noise the two models' all-position penalties were 3.25% and 4.73%. At 5% they were 4.95% and 7.66%. With 3% z and 10% attention-read noise, one seed reached 5.17%. The separately reported dense-projection combination includes Q, K, V, projection of the attention output, both feed-forward products and final logits. The graded sweep reused the two clean training seeds, identical test windows, and finite-window evaluation of the first 32 configurations. [Individual, joint, and late-position results](next_character.json)

## What each operation does

Each of the two residual blocks has three heads, eight positive features per head and a total embedding width of 48. Query and key features use ELU + 1.001. Each head carries a feature-by-value matrix S and a normalizer vector z. It adds the current outer product kvᵀ to S and the key k to z, then returns (qᵀS)/(qᵀz). There is no forget gate or learned positional code. A two-layer GELU feed-forward network and layer normalization complete the block. Training used clean causal kernel attention. A sequential noiseless replay per model matched the parallel clean prediction losses to within 0.00005 nats per target. Disabling history replaces each attention output with its current value vector. The residual stream and other trainable operations continue to function.

The perturbation standard deviation is a fraction of that operation's field RMS. Independent Gaussian errors have unit expected relative squared norm before multiplication by the squared noise level. For a stored state, S and z each set their own noise scale for each sequence, head, layer and token. At each new token, the experiment perturbs the previous, possibly noisy state and adds the current increment. The snapshot control corrupts a copy for readout while keeping the uncorrupted current state. New-write noise scales to the increment alone. An exact refresh supplies an authoritative S,z after ingesting each fourth or eighth token using that layer's actual incoming k,v. It needs a protected copy of the full state or a mechanism to reconstruct it. The simulation provides that copy exactly.

In the direct scan experiment, each arriving K,V is stored once. Every future query accesses the same stored vector. The first matrix product computes similarities to all available keys. Noise is scaled to the RMS score row over causal positions only. The noisy scores feed both the denominator sum and the product with the stored values. Independent noise on this second matrix product scales to its output RMS. Cost per query grows with accessible context, and K,V storage grows with context. All numerator and denominator reductions, routing, divisions, nonlinearities, embedding lookups and normalizations are ideal unless explicitly noisy in the tested condition. A field denominator below 0.00001 is clamped to that positive floor. The data file reports clamp counts, including large excursions under repeated noise.

Dense-product perturbations cover Q, K, V, attention output projection, two feed-forward projections and final logits. The frozen-error control applies a distinct fixed I + σQ mixing matrix to each of these outputs, where Q is random orthogonal and fixed across each model's entire test. Every dense output therefore has exactly σ relative perturbation in Euclidean norm. Both frozen and independently sampled errors are simple optical surrogates. They omit hardware-specific gain drift, tooth-dependent transfer functions, device saturation, correlated optical errors and a finite photon budget.

## Data and reproduction

The standard-library corpus contains 1,195,224 training characters from 413 source modules and 165,311 held-out characters from 69 other modules. Identical full docstrings were removed before the split. We extracted docstrings of at least 40 characters, folded whitespace and used a fixed printable-character vocabulary with separator, newline and unknown tokens. A SHA-256 split on the module path keeps whole modules in a single partition. Each clean model trained for 400 updates on batches of 32 randomly sampled 64-character contexts. Evaluation scored the same 192 nonoverlapping held-out windows of 128 characters, or 24,576 predictions per model. Each condition used one noise draw per trained model, with common seeds where possible. The JSON stores corpus and evaluation hashes, optimizer replay seeds, per-model loss, accuracy, and paired standard errors over windows. These tests cover local technical prose and short contexts. They do not establish language-model scale or a noise tolerance for retrieval-intensive workloads.

Run from this directory on CPU with the supplied Python 3.10 standard-library tree, PyTorch 2.12 and NumPy. The synchronous data and noise generation use only local files. This host's PyTorch interpreter is in the decoherence environment.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 /home/cadmium/miniconda3/envs/decoherence/bin/python next_character.py --stdlib /usr/lib/python3.10
```
