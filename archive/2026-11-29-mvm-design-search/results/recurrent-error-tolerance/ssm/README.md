# State-space alternatives under recurrent storage error

The experimentally simpler alternative here is a **single 128-component register with a learned replacement gate**. On a delayed selective-copy test, 3% independent storage noise per interval plus 10% output-read noise gave **19.3% value-vector NRMSE at delay eight**. Increasing storage noise to 15% gave **45.9% NRMSE** despite virtually unchanged identity recall. A Mamba-2 head that keeps many keyed associations exhibits the same accumulation issue as linear attention. The original Mamba paper connects a scalar selective recurrence to a gated update. The Mamba-2 paper reports that state size affects associative recall. [Mamba](https://arxiv.org/abs/2312.00752) · [Mamba-2 associative recall](https://arxiv.org/html/2405.21060#S9.SS1)

## Short selective copy with a trained gate

The model receives a unit 128-vector and a noisy marker feature on every step. It learns two parameters, $g_t=\operatorname{sigmoid}(w z_t+b)$, then stores $h_t=(1-g_t)h_{t-1}+g_t x_t$. The desired vector is the latest marked input. Three clean training runs each used 256 streams of length 64. On each of 12 held-out episodes, 128 different trajectories start with a previous value, receive a fresh marked value and then encounter a specified number of unmarked distractors. Only the noisy marker feature controls the gate. All measurements use new values and masks. The first replacement gate averages 0.990.

| Intervening distractors | Clean value error | 3% storage + 10% read | 15% storage + 10% read | Top-1 with 15% storage + 10% read |
|---:|---:|---:|---:|---:|
| 1 | 10.0% | 14.7% | 20.8% | 99.7% |
| 8 | 14.2% | 19.3% | 45.9% | 99.5% |
| 32 | 21.9% | 29.2% | 86.8% | 98.5% |
| 128 | 41.2% | 52.4% | 160.9% | 92.2% |

Storage noise is an independent zero-mean perturbation to the whole register after every hold, with RMS norm relative to the ideal unit value. Final read noise is relative to the actual returned vector. Training uses the expected squared loss of isotropic values, computed exactly using second moments. This register stores one most-recent selected value and has no keyed random access. Its trained gate, writes and reads are numerical. A physical implementation also needs mark detection, a selectable optical coupler, enough hold contrast, and characterized loop fluctuations. [Learned gate results](learned_gate.json) · [Training and evaluation](learned_gate.py)

## Delay and precision budget with an ideal gate

An independent control holds a unit vector perfectly over $L$ irrelevant inputs, adds independent isotropic noise of RMS norm $s$ after each hold, and uses a single final read with error $r$ relative to the actual field norm. The expected squared value error is $Ls^2+r^2(1+Ls^2)$. For a **20% end-to-end RMS budget** the admissible per-hold noise is as follows.

| Delay | With 10% final-read error | With 16% final-read error |
|---:|---:|---:|
| 1 | 17.2% | 11.8% |
| 8 | 6.1% | 4.2% |
| 32 | 3.05% | 2.09% |
| 128 | 1.52% | 1.05% |

The ceiling assumes independent noise of fixed absolute size and an exact initial write. If the fresh perturbation each interval instead scales with the actual stored field, the expected squared error before read is $(1+s^2)^L-1$. At 15% storage noise and lag 128, simulated analog error reached **169.8%** under fixed unit normalization and **402.3%** under actual-state normalization. A hold gate that leaks 0.5% of the incoming distractor field at each interval produced **47.6%** error at lag 128 even with zero additional noise. One-time 16% final read noise gave **16.0%** error independently of delay. [Hold and noise controls](tolerance.json)

## Many keyed associations with a Mamba-2 recurrence

The recurrence is $S_t=a S_{t-1}+v_t k_t^{\mathsf T}$ with $y=S q$. This is the Mamba-2/SSD inner recurrence with a constant decay and supplied signed features. At $a=1$ it is the unnormalized numerator of signed dot-product attention. The model omits learned projections, direct skip, output gate and convolution. Each of 12 shared episodes uses the previous optical study's 128 unit-norm random keys and values. The query for each stored item has cosine 0.70 to its key. State noise is iid Gaussian per entry after **every** write. Its expected squared Frobenius norm is $s^2\lVert S_t\rVert_F^2$ just before noise injection.

| Decay per token | Per-interval state RMS | Top-1 on all 128 values | Oldest quarter top-1 | Newest quarter top-1 | Vector error relative to this core's clean output |
|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 99.9% | 99.7% | 100% | 0 |
| 1 | 3% | 99.8% | 99.7% | 100% | 20.1% |
| 1 | 15% | 67.5% | 67.4% | 66.7% | 178.3% |
| 0.99 | 0 | 89.8% | 68.5% | 100% | 0 |
| 0.99 | 15% | 70.0% | 29.4% | 99.2% | 122.3% |
| 0.97 | 0 | 41.9% | 0% | 100% | 0 |
| 0.97 | 15% | 39.9% | 0.3% | 99.5% | 62.5% |

With $a=1$, a single 15% RMS perturbation to the final matrix state gave **99.8% top-1** and **12.2% error** relative to its clean outputs. A single output MVM disturbance of 16% yielded **99.9% top-1** and **16.0% error**. Reapplying noise on every interval leads to a different result. Faster forgetting preferentially preserves recent associations while suppressing older ones. Both the noiseless core and the hardware proxy have substantial continuous-value error even with high identity accuracy because signed keys interfere. These are retrieval and precision tests of the stated core, separate from an end-to-end evaluation of a pretrained Mamba model. [All settings and uncertainty across episodes](tolerance.json) · [Archive comparison](../../../archive/2026-11-25-mvm/notes/scattering_multipliers.md#matrix-memory-for-mamba-2-and-linear-attention)

The two programs can be rerun from this directory with NumPy and SciPy installed.

```sh
export OPENBLAS_NUM_THREADS=1
python tolerance.py
python learned_gate.py
```
