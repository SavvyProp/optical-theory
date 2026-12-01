# Choosing the DFG guide length for the 1024 × 1024 eight-rail multiplier

With the reference type-II waveguide cross-section, **0.70 mm gave the lowest forward-read energy among the tested lengths**, 80.3 fJ per useful real MAC. Doubling the 0.35 mm length saved 42%. Extending the existing 0.75 mm design to 0.96 mm raised its energy by 63%. A 1.50 mm guide became attractive when its group-velocity mismatch was reduced enough to preserve the 0.75 mm guide's spectral acceptance.

## Matched length sweep

Each run uses the same two independently drawn row-normalized real 1024 × 1024 matrices, four probe vectors and device seed. The two arrays are cascaded on the native optical ports. Energy is the mean electrical energy per forward MAC across the two stages. The second field error is cumulative relative to the ideal two-matrix composition. Gain is the minimum local signal gain on the sampled vectors in each stage.

| Uniform guide length | fJ/MAC | One-stage / two-stage optical-field RMS error | Stage 1 / stage 2 minimum gain (dB) |
|---|---:|---:|---:|
| [0.35 mm](uniform-0.35mm.json) | 138.1 | 16.3% / 22.1% | +0.002 / +0.000 |
| [0.65 mm](uniform-0.65mm.json) | 80.7 | 16.4% / 22.4% | +0.067 / +0.060 |
| [0.70 mm](uniform-0.70mm.json) | **80.3** | 16.5% / 22.6% | +0.085 / +0.076 |
| [0.75 mm](uniform-0.75mm.json) | 81.7 | 16.6% / 22.8% | +0.106 / +0.094 |
| [0.80 mm](uniform-0.80mm.json) | 85.4 | 16.7% / 23.0% | +0.130 / +0.115 |
| [0.85 mm](uniform-0.85mm.json) | 92.3 | 16.9% / 23.4% | +0.157 / +0.138 |
| [0.96 mm](uniform-0.96mm.json) | 132.9 | 17.5% / 24.5% | +0.229 / +0.197 |
| [1.05 mm](uniform-1.05mm.json) | 320.3 | 22.8% / 33.7% | −1.020 / −1.521 |
| [1.50 mm](straight-1p5.json) | — | The compiler encountered a near-zero conversion on required frequency pairs. | — |

The comparison holds the interaction geometry, 24 GHz tooth spacing, 66 visits, 267 weight addresses, 96 vectors per weight load, 3 mm paired switches and 45 dB nominal row amplifier fixed. The read model uses a 5 mm row amplifier, passive input and partial-result returns, symmetric vacuum noise, a 0.36 dB weight-mask trim, 360,000 photons per encoded unit, and 25% pump wall-plug efficiency. Each vector performs 1,048,576 useful real MACs. The ledger includes matrix pump fill and refill, RF switching and row pumps. Prepared comb generation, external control, cooling and writes are additional costs. These are finite tests of dense matrices. Particular matrices that concentrate weight on weak frequency pairs can perform worse.

## Why the curve turns up

In weak conversion the power transferred by a given tooth pair at fixed pump power is proportional to

\[
\eta_{\rm norm} L^2
\left[\frac{\sin(\Delta k_{jk}L/2)}{\Delta k_{jk}L/2}\right]^2 .
\]

At the phase-matched center the generated field builds up along the guide. For detuned pairs it slips in phase and can begin cancelling the field built up earlier. The array uses all 132 input and 132 output frequency addresses across its two parities. In the first-order dispersion model the largest normalized sinc argument is 0.923 times the length in millimeters. The first zero reaches the extreme tooth pair at 1.084 mm. The figure depends on the group indices, the 24 GHz spacing and the 132-tooth bandwidth. [Pairwise calculation](acceptance.py) · [Acceptance and loss by length](acceptance.csv)

Going from 0.75 to 1.05 mm nearly doubles the on-center conversion at a fixed pump power. The weakest pair falls from 14.3% of the 0.75 mm peak to 0.102% of the 1.05 mm peak. In absolute terms it receives **about 72 times less converted power** than it did at 0.75 mm. Compensating those weak pairs drives up the matrix-weight pump charge. Propagation loss also accumulates. With 0.5 dB/cm in the native band the guide alone contributes 2.48 dB over 66 visits at 0.75 mm and 4.95 dB at 1.50 mm. The high-band pump propagation loss is 1 dB/cm.

## Two ways to increase useful conversion

| Matrix-guide assumption | Mean fJ/MAC | One-stage / two-stage field error | Minimum gain, stages 1 / 2 (dB) |
|---|---:|---:|---:|
| [0.75 mm reference](uniform-0.75mm.json) | 81.67 | 16.6% / 22.8% | +0.106 / +0.094 |
| [1.50 mm, both group-index mismatches halved](longer-half-mismatch.json) | **47.17** | 17.0% / 23.7% | +0.163 / +0.151 |
| [0.75 mm, twice the normalized nonlinear efficiency](stronger-0p75.json) | **49.83** | 16.6% / 22.8% | +0.106 / +0.094 |

For the longer guide, the assumed pump, signal and partial-result group indices change from 2.447, 2.437 and 2.281 to 2.442, 2.437 and 2.359. The main device target is the pump-to-partial-result group-index difference, which falls from 0.166 to 0.083. The smaller pump-to-signal difference falls from 0.010 to 0.005. Halving these differences and doubling the length preserves each pair's first-order phase mismatch times length. Peak weak-conversion power rises fourfold at fixed pump power. The actual electrical matrix-pump cost falls from about 63.7 to 29.2 fJ/MAC as the longer guide incurs additional optical loss. RF switching and row amplification still consume 18.0 fJ/MAC together. The short-guide alternative doubles normalized efficiency from 5.6 to 11.2 W⁻¹ cm⁻² while keeping the original spectral response and losses.

A second set of two independent matrices and six new vectors gave **81.59 versus 47.13 fJ/MAC** for the reference and the longer, reduced-mismatch guide. Field errors changed from 16.4% / 23.1% to 16.7% / 24.0%. Both stages retained positive minimum local gain. [Independent reference](matched-control.json) · [Independent long-guide run](matched-long.json)

The 1.50 mm guide fits the nominal 200 ps round-trip budget with 3 mm fast switches. After shortening the passive delay, the area model has 18.00 mm of adjustable equivalent input path and 13.95 mm of adjustable partial-result path. The 128 longer guides add 24.0 mm² of occupied optical sites and the shorter return spirals recover 4.2 mm². The net increase is **19.8 mm²**. Both loops need trimming for their actual modal delays to preserve the input's 0.316 ps per-visit offset and overlap with the pump. This is a flight-time and packed-area estimate. [Layout calculation](../../2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/area.py)

These engineering targets assume that modifying the cross-section preserves the stated nonlinear overlap and propagation loss. Higher-order dispersion and variation in poling and fabrication would also affect the measured two-dimensional conversion map. Kumar et al. demonstrated geometry-controlled group matching and measured that map for type-II SFG in a 4 mm lithium-niobate guide. The remaining narrow direction in the map matters here because the MVM programs both frequency indices independently. Their 5.6 W⁻¹ cm⁻² figure was calculated for lossless guiding. They measured 20 and 26 dB/cm in the native modes, and reported 0.04 W⁻¹ cm⁻² observed efficiency including optical and collection losses. This experiment establishes the dispersion mechanism. Combining the targeted mismatch with low loss and strong conversion remains a device design problem. The shared SFG write must also be checked across the same tooth pairs. All energies in this study are forward reads. [Experimental phase-matching map and loss measurements, §3.1 and Fig. 4](https://www.frontiersin.org/journals/photonics/articles/10.3389/fphot.2022.951949/full) · [Archived write and retrieval tests](../../2026-12-01-before-half-rail/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/README.md)

## Combining longer guides with shared input amplification

In a second architecture, a phase-sensitive 9 dB preamplifier on each of the eight input rails lowers the weight pump power that the downstream DFG guides need. Each preamplifier is 0.85 mm long and requires about 8.35 W peak optical pump power in the model. The table holds the drive, pump trim, brightness, matrices and six test vectors fixed within this architecture. It includes the wall energy of all eight added input pumps. [Amplifier and accounting assumptions](../../2026-12-01-before-half-rail/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/energy-drivers/README.md)

| Matrix guide with shared input amplifiers | fJ/MAC | One-stage / two-stage field error | Minimum gain, stages 1 / 2 (dB) |
|---|---:|---:|---:|
| [0.70 mm reference cross-section](preamp-uniform-070.json) | 36.25 | 14.6% / 21.5% | +0.041 / −0.030 |
| [0.75 mm reference cross-section](../results/input-preamp-holdout.json) | 36.77 | 14.7% / 21.6% | +0.061 / −0.018 |
| [1.50 mm with half the mismatch](preamp-engineered.json) | **25.36** | **14.1% / 20.8%** | +0.053 / −0.011 |

On the first stage the improved matrix guide cuts its own weight-pump charge from 21.12 to 9.71 fJ/MAC. RF switch drivers and the input and row amplifier pumps together use 15.64 fJ/MAC at this setting. A further increase in matrix-guide conversion alone cannot bring this system to 10 fJ/MAC with those loads held fixed.

The sampled gain margin is sensitive to the programmed matrices and inputs. Increasing weight-mask trim from +1.05 to +1.13 dB gave 25.54 fJ/MAC and positive minimum gains on eight vectors at the original seed. A second matrix pair with the same fixed trim gave 25.53 fJ/MAC and a −0.182 dB minimum on its second stage. [Original seed](preamp-trim.json) · [Second matrix pair](preamp-trim-independent.json)

At **+1.53 dB** fixed trim, three matrix pairs gave **26.48–26.50 fJ/MAC**, **15.0–15.6%** one-stage and **22.9–24.3%** two-stage field error. Each pair was tested on eight vectors. The minimum local gain over the six separately programmed stages and all probes was **−0.016 dB**. The held-out pair gave **26.48 fJ/MAC**, **15.0% / 22.9%** field error and **+0.360 / −0.016 dB** minimum gains. That is within the project's near-unity allowance on these samples. Forward gain and noise over longer cascades and SFG update accuracy in the modified guide remain to be tested. [First pair](preamp-margin-first.json) · [Second pair](preamp-margin-second.json) · [Held-out pair](preamp-margin-holdout.json)

## Reproduction

Run from the repository root in a Python environment with NumPy and SciPy. Change the length for the uniform sweep. Add `--eta 11.2` for the short-guide efficiency sensitivity. The separate validation pair uses `--seed 482191 --calls 6` for both configurations. For the input-amplified holdout, use `--mask-db 1.53 --seed 280211 --calls 8` in the last command.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python archive/eight-rail-forward-energy/soa_replay.py \
  --rf 3 --grp 2 --opalen 5 --outgain 45 --bright 360000 --mask .36 \
  --seed 704993 --calls 4 --sg 0 --ig 0 --length .75 --wigner --out /tmp/guide-075.json
python archive/eight-rail-energy-followup/lengths/walkoff.py --mismatch-fraction .5 \
  --rf 3 --grp 2 --opalen 5 --outgain 45 --bright 360000 --mask .36 \
  --seed 704993 --calls 4 --sg 0 --ig 0 --length 1.5 --wigner --out /tmp/guide-150.json
python archive/eight-rail-energy-followup/lengths/acceptance.py
python archive/eight-rail-energy-followup/lengths/walkoff.py --mismatch-fraction .5 \
  --input-preamp --length 1.5 --input-db 9 --input-mm .85 --rf 4.5 --rf-group 2 \
  --row-mm 4.5 --row-db 43 --brightness 500000 --mask-db 1.05 \
  --seed 384521 --calls 6 --out /tmp/guide-150-input-gain.json
```
