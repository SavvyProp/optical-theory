# A linear-attention head with a clock-controlled output gain

Removing the accumulated denominator gave **12.77 clean perplexity** on the same next-character test as the normalized head (**12.70**). Injecting 15% RMS noise into the entire old value state on every token increased the clock-controlled model’s perplexity by **1.32%**. Adding 10% RMS noise to each attention read brought the increase to **1.40%**. This is a trained model that needs one accumulating matrix per head and a deterministic gain schedule. [Clock-controlled results by seed](clocked.json) · [Normalized control](../learned/next_character.json)

For head width $F=8$ and token position $t$ starting at one, the head accumulates $S_t=S_{t-1}+k_t v_t^{\mathsf T}$ and returns $q_t^{\mathsf T} S_t/(F t)$. Query and key features remain positive. The gain depends only on position within the sequence. An ordinary normalized head also accumulates $z_t=\sum_{i\le t}k_i$ and divides by $q_t^{\mathsf T}z_t$. Changing that rule changes the attention map. Each of the two clock-controlled models trained from scratch with the new rule.

| Clock-controlled condition | All 128 positions, PPL | Last 32 positions, PPL | All positions, top-1 |
|---|---:|---:|---:|
| Clean | 12.769 | 13.549 | 27.16% |
| Fresh 5% old-matrix noise per token | 12.778 | 13.561 | 27.00% |
| Fresh 15% old-matrix noise per token | 12.937 | 13.888 | 26.63% |
| 15% old-matrix noise and 10% attention-read noise | 12.948 | 13.919 | 26.90% |
| 10% attention-read noise alone | 12.776 | 13.554 | 27.17% |
| 10% noise on every dense projection | 13.384 | 14.250 | 26.16% |
| 15% old-matrix noise and 10% on every dense projection | 13.573 | 14.608 | 25.67% |
| 15% old-matrix noise and 10% on each dense projection, KV write and attention read | **13.550** | **14.556** | **25.80%** |
| 15% old-matrix noise and 16% on each dense projection, KV write and attention read | **14.553** | **15.614** | **24.13%** |
| Use only the current token at position one | 14.877 | 15.221 | 23.16% |

The joint 10% and 16% product settings raise overall perplexity by **6.11% and 13.97%** relative to the clock-controlled model's clean output. On the final 32 positions these penalties reach **7.43% and 15.24%**. At 16% the final positions have higher loss than the clean no-history ablation. Gaussian noise is drawn separately at the output of each learned dense product (weights held fixed), in each newly written outer product and in each recurrence read. A new sequence of noise draws at later operations can move individual settings slightly up or down. A physical static transfer or repeated correlated channel leakage could behave differently.

Both models have 42,818 trainable parameters, two residual blocks and three heads per block. They use the same initialization seeds, clean optimizer, 400 training steps of 32 windows of 64 characters, and deduplicated Python standard-library docstrings. Evaluation uses 192 held-out windows of length 128. The script verifies the corpus and held-out window hashes against the control. Perplexities here are the exponential of the mean cross entropy across both fits and all scored positions. Removing the entire history in both layers increases perplexity by 16.5%, so the clock-controlled models do use sequence context. Source-specific next-character prediction can exploit local information and redundant features, and character accuracy gives no direct measure of recovery of an arbitrary vector or distant key. [Control protocol](../learned/README.md) · [Training and evaluation](clocked.py)

Each storage perturbation is independent, Gaussian, and normalized to the RMS of the current old matrix per head before adding that token’s write. Attention-read noise perturbs the output of the matrix–vector product per query, per layer. Dense noise also affects the learned input, output, feed-forward and logit projections. With 15% storage noise alone, perplexity rose by 1.23% and 1.41% across the two fits relative to their own clean models. Both the clean and perturbed tests assume an exact reset at each sequence boundary, exact clock gain and noiseless control. Physical dynamic range, timing, correlated or systematic errors, optical state gain and longer unreset histories require their own tests.

From this directory, run the same CPU PyTorch environment as the normalized control. Generate the sibling normalized result first.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 /home/cadmium/miniconda3/envs/decoherence/bin/python clocked.py
```
