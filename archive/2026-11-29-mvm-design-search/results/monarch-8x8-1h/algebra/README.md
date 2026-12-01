# Eight-guide MVM algebra and independent loaded tests

An 8×8 tile can do 64 independently weighted real MACs in one guide traversal. At native width 64, eight guides can implement an arbitrary 64×64 matrix in eight visits each by rotating interleaved input groups past stationary output accumulators. The cooperative Fourier star also takes eight visits per guide. It uses the otherwise unwanted idlers through interference, at the cost of a larger programmable pump spectrum. On independent dense loads its restored first-stage estimate was **6.53–6.68 core fJ/MAC at 9.62–10.30% field RMS**. Its two-stage error was 14.35–15.12%. Delivering fresh weights on each vector raised the first-stage cost to 15.07–15.21 core fJ/MAC at 9.83–10.00% RMS. Sparse inputs, coherent peaks and nulls expose a substantially smaller operating range than the matrix compiler alone implies. [Dense and stress runs](star-stress.jsonl) · [Fresh-weight replay](star-fresh.jsonl)

## Which architectures cover arbitrary matrices?

| Native 64 realization | Calls to local weighted guides | Coverage |
|---|---:|---|
| Two block-diagonal banks and a cyclic AWGR | 16 | Exactly one rank-one 8×8 map per input/output lane pair. A single rank-one term omits median 78.8% of a row-normalized Gaussian matrix in Frobenius norm. |
| Eight-term sum of those Monarch maps | 128 | Arbitrary, via eight separate block-SVD components. The orthogonal target $H_8\otimes I_8$ still has 35.4% error after seven terms. |
| Nine serial affine-plane banks from the archive | 72 | Full local Jacobian at a programmed permutation. |
| Seventeen serial banks from the archive | 136 | Arbitrary, via pivoted triangular factors including zero diagonal pivots. The independent physical-routing replay reached $1.7\times10^{-15}$ relative error or better. |
| Rotating inputs and contiguous outputs | 64 | All entries programmed directly. Native input group $p$ contains $x_{p+8j}$ and output guide $i$ accumulates $W_{8i+k,p+8j}x_{p+8j}$ at $8i+k$. |
| CRT selectors at moduli 8 and 9 | 72 | All entries on 64 contiguous native teeth. A 9-port AWGR and one scheduled catch port reject every undesired idler center. |
| Cooperative padded Fourier star | 64 | All entries with a fixed distributed output phase, eight spatial samples per pump-address class, and at most 120 pump addresses per guide per visit. |

Guarded rectangular 4-input ×8-output tiles trade twice as many slots for a wider isolation band. In a 64-wide test with a jointly passive frequency mux, 2° partial-field jitter and matched native line-center gain, they gave 7.14% full optical field RMS at 1.87 times the raw squared weight sum. This test starts at the separated input rails. [Passive guard test](passive-mux.jsonl)

The direct real tile schedule reaches the dimension lower bound of 4,096 coefficients divided by 64 real controls per visit. The star trades that local 64-address assumption for spectral headroom. The archive also supplies exact multiple-Hankel and repeated Fourier constructions. Their gain, storage, area and restoration models differ from the ideal operator proofs. [Full basis tests and noise sensitivities](basis-results.json) · [Archived Monarch proof](../../../archive/2026-11-25-mvm/notes/scattering_multipliers.md) · [Hankel alternatives](../../../design/hankel-systems.md) · [Original Monarch factorization](https://proceedings.mlr.press/v162/dao22a.html)

## Native scaling with eight physical guides

| Resource | 64 | 128 | 256 |
|---|---:|---:|---:|
| Source pump-frequency union on the contiguous grid | 127 | 255 | 511 |
| Allowed working pitch from 12.5, 25, 50 GHz under 6.5 THz | 50 GHz | 25 GHz | 12.5 GHz |
| Strict 8×8 rectangle, slots per vector | 8 | 32 | 128 |
| Capped 8×8 CRT, slots per vector | 9 | 36 | 144 |
| Growing star, data teeth per input rail | 8 | 16 | 32 |
| Growing star, max padded pump teeth per guide and visit | 120 | 248 | 504 |
| Growing star, slots per vector | 8 | 16 | 32 |
| Growing star, useful MACs per guide visit | 64 | 128 | 256 |
| Growing star, installed guide–frequency pairs across the complete weight program | 1,016 | 2,040 | 4,088 |
| Strict rectangle / growing star, TOPS at a common 200 ps slot | 5.12 / 5.12 | 5.12 / 10.24 | 5.12 / 20.48 |

For $N=64K$ let $M=N/8$ and put input $q=p+8j$ on rail $p$. With pump frequency $u$, the output is $u-q$. Site $s$ supplies a fixed phase $\exp(2\pi i s j/8)$ after carrier compensation. Add conjugated data phase $\exp(2\pi i c j/M)$ on cycle $c=0,\ldots,K-1$. The $M$ values $Ks+c$ give all Fourier rows. Fourier-transform $W_{u-q,q}$ across $j$, padding out-of-band rows with zero, and program the selected coefficient with factor $\sqrt8/M$. This includes the passive eight-way star's amplitude transfer. All native and unwanted raw idlers agreed with the target to $6.7\times10^{-15}$ or better on fresh dense and dense rank-$N/2$ targets. The ideal squared pump-coefficient sum is $(64/N)\lVert W\rVert_F^2$. Larger-width energy and loaded precision are unverified. The eight nonlinear guides, eight signal registers, eight idler registers and balanced 8:1 output star can stay fixed in count. Each restored core needs pump access per guide, phase-control paths and output amplification. The extra cycle phasing, hundreds of simultaneous pump teeth, longer registers and broader restoration require physical closures. Strict folding requires optical panel selection, retention and replay even with eight fixed nonlinear guides. [Scaling code and counts](scaling.json) · [Guard alternatives, scheduling and passive part tradeoffs](construction-notes.md)

## Where the loaded star works

The frozen aggressive component target has 25 GHz pitch, 180,000 photons per unit input tooth, 4× archived conversion slope, 96-vector weight reuse, 27.5 dB amplifier setting with 0.9 dB trim, spontaneous emission factor 1, 40 dB facet isolation, 0.15 ps pump walkoff, 0.15 dB register laps, 1.4 dB signal ports, 1.5 ps input-switch edges and a 0.9 ns modeled vector issue interval. The postamplifier saturable energy setting is 30 pJ. Stage two received the actual stage-one waveform. The main panel used two independent matrix/device seeds, 12 calls and two independent vectors per call per seed. High-crest tests used three or four aligned inputs and one stage. A separate repetition ran 96 calls on four matrix classes. [Frozen configuration and source round](frozen-star.json) · [Full ordinary and adversarial data](star-stress.jsonl) · [96-call stress](star-stress-96.jsonl)

| Target or load | One-stage full field RMS | Consequence |
|---|---:|---|
| Dense row-normalized, orthogonal, dense rank-32 | 9.62–10.30%, 9.60–9.94%, 9.93–10.26% | All three classes reached the approximate-inference accuracy region on these random vectors. |
| Dense matrix, only two edge inputs active at bounded amplitude | 39.49–42.29% | Low total signal leaves little margin above the amplifier noise. |
| Identity / anti-identity, dense random input | 13.69–13.78% / 15.52–15.58% | A per-matrix gain trim alone does not repair all spectral errors. |
| Zero matrix | Absolute 0.061–0.063 field units RMS per native tooth | The ideal signal is zero. On the 96-call partial-zero-row test, the commanded dark rows had 0.066 units RMS. |
| Dense orthogonal $I-2\mathbf1\mathbf1^T/64$, all $x_j=1$ | 39.3–40.0% | Input and output have equal unit coordinates. Coherent peaks still give roughly −3.5 dB loaded transfer. |
| Row-normalized $\mathbf1\mathbf1^T/8$, all $x_j=1$ | 53.5–55.3% | The requested 95.1 pJ packet peaks at 152 W. One model run delivered 39.4 pJ and 60.9 W, with −7.22 dB projected gain. |

Doubling waveform resolution from 384 to 768 samples per comb period and distributed propagation from four to eight slices preserved the large aligned errors, including on dense, full-rank and well-conditioned targets. Component electrical estimates exclude unpriced controls and stationary overhead. [Resolution check](star-stress-refinement.jsonl)

**Fixed native carrier phase improves crest handling.** Apply the same carrier phases $\theta_q$ at both stage ports and program the physical DFG matrix as $e^{i(\theta_r+\theta_q)}W_{rq}$ with the matching coherent leakage compensation. On one independent aligned panel, a quadratic phase mask reduced identity error from 40.3% to 9.9%, and reduced the desired peak from 2.38 W to 0.07 W. The normalized rank-one projector improved from 40.4% to 8.9%. The larger-gain row-normalized positive matrix still had 42.5% error. Across two independent devices, the quadratic code gave 10.1% on the aligned orthogonal Householder and 42.5–42.6% on the larger-gain positive matrix. Selecting identity input signs to realign the field gave 27.0–27.2% RMS with that chirp. On two fresh dense draws the chirp cost differed from the flat program by under 0.01 core fJ/MAC at the stored precision. More generally some admissible real sign vector always has peak-to-average power at least $4N/\pi^2$. Averaging $\sum_q|\cos(\theta_q-\phi)|$ over $\phi$ gives $2N/\pi$, and choosing the matching signs attains that projection. [Native phase-code replay](chirped-native.jsonl)

A separate stationary eight-guide Fourier bank used a ring-assisted phase ramp, 127 physical pump carriers and an independently compiled bounded-spectrum pump waveform. Its finite-rail and loaded tests stayed near or above the 10% target. A 200 ps cross-platform footprint approximation is about 80–81 mm² with bundled returns or 97 mm² with separate returns, plus 16 pump fiber interfaces and dedicated routing. The area allowance includes eight extra optical code rings and seven circular-input split/rejoin paths. [Bounded-spectrum loaded compiler tests](joint-sweep.jsonl) · [Separate field controls](fourier-rails.jsonl)

Reproduce the independent device panel from this directory with `OPENBLAS_NUM_THREADS=1 python star_stress.py --kind all --calls 12 --seeds 2 --out /tmp/star-stress.jsonl`. The recorded dense two-stage replay matched the stored RMS, native RMS, minimum gain and fJ/MAC exactly. [Software versions and source hashes](replay-metadata.json)
