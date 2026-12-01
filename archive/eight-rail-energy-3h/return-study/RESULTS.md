# Eight-rail pump-reuse and single-parity results

Evidence updated 2026-11-29 10:37 UTC.

Each result counts 1,048,576 real MACs per independently completed vector. RMS is the normalized full-record optical field error after one stage and after two cascaded stages. Gain is the weakest observed local coherent gain, including both lanes when present. Energy is the mean wall-supply cost per stage. The native eight-rail, 500,000-photon-per-unit ports are preserved.

The main comparison uses the 1.00 mm narrow-ridge material projection, 3 mm native RF electrodes, the fourth-port PLACE-spiral route, 10% pump sources, 1.5 dB fresh ingress and 3.3 dB external return. The favorable package sensitivity assumes 0.7 dB ingress and 1.7 dB return for both matrix and amplifier pumps. Footprints are optimistic occupied photonic areas with external fiber storage. The normalized type-II conversion and package are modeled combinations. [Physical material assumptions](../materials/README.md) · [Electrical boundary](../accounting.md) · [Layout assumptions](../native-layout.md)

## One vector per issue

| Physical case | Probes | fJ/MAC | RMS 1 / 2 | Weakest gain | Useful TOPS | Packed mm² | TOPS/mm² |
|---|---:|---:|---:|---:|---:|---:|---:|
| [128 guides, nominal routed screen](../routed-fourth-port/raw/00025-semantic.json) | 3 | 248.61 | 15.42% / 23.14% | +0.011 dB | 313.01 | 1,075.10 | 0.291 |
| [64 guides, even fanout of eight, matched gains](single-parity/routed-equal.json) | 3 | 242.42 | 18.26% / 27.06% | +0.175 dB | 313.01 | 593.50 | 0.527 |
| [64 guides, balanced four-way fanout, holdout 1](single-parity/balanced-A-held1.json) | 6 | 151.46 | 16.65% / 24.97% | -0.035 dB | 313.01 | 592.51 | 0.528 |
| [Same balanced array, holdout 2](single-parity/balanced-A-held2.json) | 6 | 151.37 | 16.63% / 24.63% | -0.098 dB | 313.01 | 592.51 | 0.528 |
| [Balanced, row gain lower by 1.25 dB, holdout 1](single-parity/qualified-quiet-held-zero.json) | 4 | 180.68 | 16.19% / 24.21% | +0.011 dB | 313.01 | 592.51 | 0.528 |
| [Same lower row gain, holdout 2](single-parity/qualified-quiet-held-zero2.json) | 4 | 180.57 | 16.19% / 24.03% | -0.031 dB | 313.01 | 592.51 | 0.528 |
| [Balanced, row gain lower by 2.55 dB, holdout 1](single-parity/strict-held1.json) | 4 | 222.50 | 16.34% / 24.74% | +0.062 dB | 313.01 | 592.51 | 0.528 |
| [Same lower row gain, holdout 2](single-parity/strict-held2.json) | 4 | 222.34 | 16.31% / 24.49% | +0.017 dB | 313.01 | 592.51 | 0.528 |

## Two independent vectors per issue, same matrix

| Physical case | Probes | fJ/MAC | RMS 1 / 2 | Weakest gain | Useful TOPS | Packed mm² | TOPS/mm² |
|---|---:|---:|---:|---:|---:|---:|---:|
| [2 × 128 guides, independent returns](dual-routed-control.json) | 6 | 253.38 | 15.37% / 23.08% | -0.040 dB | 626.02 | 2,150.21 | 0.291 |
| [2 × 128, serial weight](dual-routed-shared.json) | 6 | 178.85 | 15.92% / 23.33% | -0.152 dB | 626.02 | 2,183.33 | 0.287 |
| [2 × 128, serial weight, independent holdout](dual-routed-heldout.json) | 6 | 178.77 | 15.99% / 23.47% | -0.148 dB | 626.02 | 2,183.33 | 0.287 |
| [2 × 128, independent, favorable package](dual-routed-premium-control.json) | 6 | 161.25 | 15.49% / 23.33% | -0.059 dB | 626.02 | 2,150.21 | 0.291 |
| [2 × 128, serial, favorable package](dual-routed-premium-shared.json) | 6 | 122.51 | 16.04% / 23.60% | -0.164 dB | 626.02 | 2,183.33 | 0.287 |
| [2 × 64 balanced guides, independent returns](single-parity/paired-control.json) | 6 | 153.15 | 16.33% / 24.60% | -0.058 dB | 626.02 | 1,185.02 | 0.528 |
| [2 × 64 balanced, serial weight](single-parity/paired-shared.json) | 6 | 112.99 | 19.67% / 29.81% | -0.072 dB | 626.02 | 1,201.59 | 0.521 |
| [2 × 64 serial, jointly programmed and calibrated](single-parity/paired-joint.json) | 6 | 118.75 | 18.10% / 27.39% | -0.069 dB | 626.02 peak / 152.34 sustained | 1,203.35 | 0.520 peak / 0.127 sustained |

## Known storage dispersion and concentrated signals

| Physical case | Probes | fJ/MAC | RMS 1 / 2 | Weakest gain | Useful TOPS | Packed mm² | TOPS/mm² |
|---|---:|---:|---:|---:|---:|---:|---:|
| [64 balanced, −10/−10 ps²/km](single-parity/qualified-quiet-held-neg10.json) | 4 | 181.44 | 16.23% / 24.27% | +0.011 dB | 313.01 | 592.51 | 0.528 |
| [Same negative dispersion, second holdout](single-parity/qualified-quiet-held-neg10b.json) | 4 | 181.32 | 16.24% / 24.08% | -0.035 dB | 313.01 | 592.51 | 0.528 |
| [64 balanced, +50/+50 ps²/km](single-parity/qualified-quiet-held-plus50.json) | 4 | 200.27 | 16.79% / 24.99% | +0.025 dB | 313.01 | 592.51 | 0.528 |
| [64 balanced, nominal gain, focused reflection](single-parity/balanced-A-focus.json) | 4 | 200.86 | 39.34% / 70.96% | -2.488 dB | 313.01 | 592.51 | 0.528 |
| [64 balanced, lower row gain, focused reflection](single-parity/qualified-quiet-focus-zero.json) | 4 | 246.31 | 48.19% / 97.28% | -2.595 dB | 313.01 | 592.51 | 0.528 |
| [64 balanced, stiffer OPAs and +8 dB row, focused reflection](single-parity/focused-capacity.json) | 4 | 136.03 | 33.49% / 53.10% | -1.856 dB | 313.01 | 589.07 | 0.531 |
| [2 × 128, 1.05 mm, independent focused outputs](dual-00066-independent-focus.json) | 8 | 111.50 | 22.20% / 41.42% | -2.167 dB | 626.02 | 2,616.62 | 0.239 |

Each paired result uses 96 total same-matrix vectors, split into 48 two-vector issues. The next stage loads a distinct matrix and receives the full noisy optical output on each lane. Cold plus measured hot refills estimate the 96-vector resident horizon. The probe count is the number of optical vectors actually propagated per stage. A single vector with a unique matrix cannot claim the pair's energy or throughput.

The standard series link allows 0.75 dB 770 nm insertion including a middle native dump, 25 dB native rejection at each of three selectors, 0.001 ps² residual spectral curvature, 5 fs timing jitter and 0.02 rad carrier jitter. Active high-band registration is budgeted at 1 mW per link. The two-array 64-guide control and series reader were each set to their own calculated passive-optimal feedback before the evaluated matrices were drawn. [Handoff and residual-field model](two_lanes.py) · [Passive native leakage](wdm_link.py) · [64-guide derivation and calibration](single-parity/README.md)

The bounded single-parity inverse attenuates unimportant exterior rows using the physical row-filter response. Native output and out-of-band fields continue through the nonlinear simulation. A root-mean-square score on dense inputs describes that ensemble. The concentrated tests show the shorter dynamic range of the current amplifiers and the matrix-dependent peak pump requirement. The physical readout model covers forward reads. The native SFG gradient and rank-one update have ideal basis checks, while training-write injection, noise and storage fidelity require a physical write replay.

The favorable-package 2 × 128 series case spends 65.11 fJ/MAC on weight generation, 17.27 on the input amplifier, 12.46 on the row amplifier, 27.25 on RF and 0.41 on static trims. Increasing source efficiency to 25% gives 65.60 fJ/MAC. Continuously reusing the same matrix at 10% gives 118.35 fJ/MAC. Even granting unit source and RF efficiency and lossless fresh delivery gives 26.20 fJ/MAC on the same optical waveforms. [Physical trace](dual-routed-premium-shared.json) · [Repricing scenarios](../sensitivity.py)

The jointly programmed 2 × 64 pair retains a single weight bank for both chips. It pays for a 0.85 dB interlane route, 64 trims at 5 mW per site during the issued burst and a 1 μs calibration per matrix at the same trim power. The additional 320 nJ per matrix and the interruption of the 321.6 ns issue burst are included. This uses a modeled acquisition time and calibratable transfer, with a separate output-port native dump. [Calibration and transfer assumptions](single-parity/paired-joint.link.json)

[Complete sampled comparison and component powers](comparison.csv) · [Reproduction CLI](README.md)
