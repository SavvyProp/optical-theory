# A 1024 × 1024 complex MVM with 64 row paths

“Half a rail” describes how many **output coordinates** the hardware computes at once. The input always has eight rails of 128 independent complex coordinates. In every step the same 64 physical row paths each compute one complete row using all 1,024 input coordinates. Two steps supply the even and odd teeth of one output rail. The output has the same eight rails, optical frequencies, polarization at the interface, tooth order and nominal brightness as the input. Its mathematical value is $y=\overline{Ax}$. [Selected settings](design.json)

![Eight DFG sections along a row and the two-step wavelength schedule](reader.svg)

## How the light moves

1. **Store and replay the input.** Each of the eight native combs passes an input gain guide and has its own tapped replay path. Four taps each feed a four-step burst, giving 16 time slots. At a given input rail eight spatial copies each serve eight successive row lanes. This reuses the input field across rows.
2. **Accumulate one row.** For row $i$ and input rail $c$, guide $c$ receives that rail’s 128 signal teeth and a separate row-specific 128-weight pump. A pump tooth at $f_i+f_j$ with calibrated field proportional to $\bar A_{ij}$ contributes $\bar A_{ij}\bar x_j$ at $f_i$. The partial field proceeds through all eight guides of the **same row**, adding a different 128-term dot at each. Signal and partial use orthogonal native polarizations. Wavelength-selective couplers return the residual high-band pump to its own external store.
3. **Address the next rows.** At step $s=2r+b$, physical lane $\ell$ handles logical row $i=128r+2\ell+b$, where $\ell=0,\ldots,63$ and $b=0,1$. At steps 0 and 1, lane 0 computes rows 0 and 1 while lane 63 computes rows 126 and 127. At step 2 the same hardware begins rail 1 with rows 128, 130, …, 254. Each of the 512 weight reservoirs holds 16 distinct packets. Each packet has 128 active pump teeth. A single guide visits 129 distinct pump addresses over its schedule, since its two local row frequencies are adjacent.
4. **Deliver eight native outputs.** Row filters and a one-step delay align the even and odd subcombs. An interleaver makes a complete 128-tooth rail packet. Two shared phase-preserving gain sections restore its field, then timed switches and delays deliver it to the appropriate spatial rail. The eight rails reuse the same absolute wavelength grid. [Packet compiler](../archive/2026-12-01-before-half-rail/results/complex-dot-3h/complex_mvm.py) · [Full-period collection and release](../archive/2026-12-01-before-half-rail/results/complex-dot-3h/shared_output.py)

## What the space-for-time exchange buys

| Same 1024 × 1024 complex problem | Full rail | Half rail, only the row count changed | Selected half rail with tapped input replay |
|---|---:|---:|---:|
| Rows per step / steps per vector | 128 / 8 | 64 / 16 | **64 / 16** |
| Matrix DFG + input gain + output gain guides | 1,024 + 16 + 2 | 512 + 16 + 2 | **512 + 8 + 2** |
| Logical external weight loops × packets each | 1,024 × 8 | 512 × 16 | **512 × 16** |
| Packed optical sites | 373.99 mm² | 321.60 mm² | **190.70 mm²** |
| Ideal issue interval / vector rate | 1.33 ns / 750 M/s | 2.67 ns / 375 M/s | **2.67 ns / 375 M/s** |
| Trillion useful complex MAC/s | 786.43 | 393.22 | **393.22** |
| Trillion complex MAC/s per packed mm² | 2.103 | 1.223 | **2.062** |
| Independent complex coefficients per packed mm² | 2,804 | 3,260 | **5,499** |
| fJ/complex MAC at 96 reads of unchanged weights | 8.78 | 22.94 | **10.26** |
| Full optical field RMS after one / two MVMs | 20.1% / 29.3% | 23.8% / 34.3% | **27.0% / 38.4%** |
| Weakest local coherent gain over the panel | −0.058 dB | −0.223 dB | **−0.269 dB** |

The middle column isolates the row schedule. Its larger replay tree spends a substantial area and pump budget splitting and aligning the input. The selected half rail also changes the replay network, matrix length, electrodes and gain. It trades about 49% of the occupied area and 50% of the vector rate for the same 1,048,576 independent coefficients. At eight real-equivalent operations per complex MAC the selected modeled ceiling is 3,146 real-equivalent TOPS. Each energy denominator is one useful **complex** MAC. [Comparable numerical receipts](evidence/comparison.json) · [Selection controls](../archive/half-rail-controls/README.md)

The quoted footprint is an optimistic packed-site sum for a multiplier sharing a larger layout. On this layout the ledger carries 1,044 pump interfaces plus 16 data ports. If all use individual 127 µm pitch slots across four edges of a square die, escape alone implies about **1,133 mm²**. The wider component-allocation estimate is **2,259 mm²**. These are alternative geometry assumptions. The selected design counts one independent pump channel per matrix guide, with external fiber area excluded. Polarization or spatial-mode packing would require its own isolation, loss and phase budget. [Area and port ledger](evidence/forward-cascade.json)

## What was simulated

The physical comparison uses the same two independent dense matrix draws, eight input vectors, 24 GHz tooth pitch, 500,000 photons per unit coordinate and a 166.67 ps step. Its second stage receives the full first-stage waveform. The ideal two-stage reference is $T_B(T_A(x))=\bar B A x$. To produce ordinary $BAx$ over two such stages, supply $\bar B$ to the second compiler. The selected point uses 8.5 mm matrix guides, a projected low-loss type-II periodically poled thin-film lithium niobate material card, 40 dB effective native-mode extinction, 0.25 dB added handoff loss and two shared output gain sections. The material projection combines 5.6 W⁻¹ cm⁻² normalized SFG efficiency with 0.5/0.5/1.0 dB/cm loss in the two native modes and the high band. It assumes that combination can be achieved in one device. The modeled peak input-amplifier pump is about 10 W during a pulse. The decoded-coordinate RMS errors are 25.8% and 37.5%. The full-field metric also sees residual light outside the desired coordinate modes. [Forward replay](evidence/forward-cascade.json) · [Experimental group-index and SFG measurements](https://doi.org/10.3389/fphot.2022.951949)

On a fresh panel, the same setting gave **10.26 fJ/complex MAC**, **26.9% / 38.4%** full-field RMS and **−0.286 dB** weakest gain. For the first panel, fixed weight-drive trims of 4.2 and 5.1 dB at the two stages raised the weakest gain to **+0.113 dB**. The price was **11.44 fJ/complex MAC** averaged across the stages and **27.9% / 43.2%** full-field RMS. These are finite two-stage results. [Independent panel](evidence/independent-forward.json) · [Positive-gain replay](../archive/half-rail-controls/gain-trim.json)

Energy counts optical pump fills and top-ups at their injection ports plus modeled electrical RF switching. The selected reader uses **43.07 fJ/complex MAC** for an all-cold call, **14.06** at eight unchanged-weight reads, **10.26** at 96 and **9.92** at steady refill. Replacing the entire matrix while keeping the generic gain reservoirs warm costs **37.14** in the same model. The 96-read estimate amortizes measured-in-simulation fill and refill terms from eight actually propagated vectors. It corresponds to roughly 10.76 nJ per vector. Online writes need their own increment, refill, control and reprogramming ledger. Upstream light generation, package services, calibration control, phase locks, cooling and the training writer are outside these figures. [Energy and reuse calculation](compare.py)

The same reader can deliver the input gradient on a transposed weight program. A separate SFG branch writes the high-band weight memory. Its ideal eight-guide option adds 170.67 ns of write slots per matrix update. [Forward, backward and weight updates](gradient.md) · [Writer schematic](writer.svg)

## Reproduction

From the repository root use Python with NumPy and SciPy and the archived solver’s compiled propagation support. The existing project environment is available at `/home/cadmium/miniconda3/envs/decoherence/bin/python`. Use a fresh output path to keep the published receipts.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B half-rail/verify.py
python -B half-rail/writer_bandwidth.py
python -B half-rail/replay.py cascade --out /tmp/half-rail-forward.json
python -B half-rail/replay.py backward --out /tmp/half-rail-backward.json
python -B half-rail/replay.py rewrite --out /tmp/half-rail-rewrite.json
python -B half-rail/compare.py
~~~

For arbitrary supplied arrays, the archived system runner accepts a complex NumPy matrix and one vector or a batch. To propagate gradients, supply $A^T$ in the matrix file and $g$ in the input file. The reader encodes them internally.

~~~sh
python -B archive/2026-12-01-before-half-rail/results/complex-dot-3h/system_run.py \
  --design-file half-rail/design.json --matrix A.npy --input x.npy \
  --simulation '{"full_period":true,"nodes":16,"iterations":5,"workers":4}' \
  --fields /tmp/native-output.npz --out /tmp/read.json
~~~
