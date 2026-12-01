# Loaded optical verification

Each completed receipt contains fields for two independently drawn real matrices in cascade, with a separate native optical waveform for every input vector. The DFG integrator propagates the signal, partial sum, and depleted weight pump through all eight column guides. The native input and output share eight optical rails, each carrying the same 132-tooth code for 128 signed real coordinates.

## Independent dense and margin checks

The table uses complete runs that include pulse guards, quantum noise in the amplifier models, realistic temporal routing, static dispersion compensation and input-column deskew. RMS is relative complex field error across the entire three-word record, including both guards. Gain is the lowest measured coherent projection across the tested inputs and both layers. The nominal delivered-pump energy amortizes one matrix fill across 96 independent reads.

| Record | Rows per step | Matrix guides | Vectors per matrix | fJ/MAC | RMS after one | RMS after two | Weakest gain, dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [117-64-holdout](results/117-64-holdout.json) | 64 | 264 | 7 | 8.405 | 13.85% | 20.51% | -0.143 |
| [119-64-holdout](results/119-64-holdout.json) | 64 | 264 | 7 | 8.410 | 14.12% | 20.51% | -0.114 |
| [121-64-positive-trim](results/121-64-positive-trim.json) | 64 | 264 | 7 | 8.411 | 14.61% | 21.66% | -0.075 |
| [123-64-positive-trim](results/123-64-positive-trim.json) | 64 | 264 | 7 | 8.416 | 14.92% | 21.75% | -0.048 |
| [118-32-holdout](results/118-32-holdout.json) | 32 | 136 | 7 | 10.843 | 14.94% | 22.02% | -0.132 |
| [120-32-holdout](results/120-32-holdout.json) | 32 | 136 | 7 | 10.856 | 15.28% | 21.94% | -0.076 |
| [122-32-positive-trim](results/122-32-positive-trim.json) | 32 | 136 | 7 | 10.850 | 15.80% | 23.35% | -0.067 |
| [124-32-positive-trim](results/124-32-positive-trim.json) | 32 | 136 | 7 | 10.862 | 16.17% | 23.36% | -0.011 |
| [125-64-full-physical](results/125-64-full-physical.json) | 64 | 528 | 6 | 9.172 | 14.78% | 21.22% | -0.018 |
| [126-32-full-physical](results/126-32-full-physical.json) | 32 | 264 | 6 | 12.296 | 15.66% | 22.42% | +0.031 |
| [151-128-native-only](results/151-128-native-only.json) | 128 | 528 | 6 | 6.288 | 13.99% | 20.27% | -0.149 |
| [152-128-native-only](results/152-128-native-only.json) | 128 | 528 | 6 | 6.296 | 15.23% | 21.89% | -0.011 |
| [153-128-native-only](results/153-128-native-only.json) | 128 | 528 | 6 | 6.294 | 14.75% | 21.44% | -0.082 |
| [158-32-compact-b4](results/158-32-compact-b4.json) | 32 | 136 | 7 | 11.262 | 15.00% | 22.09% | -0.135 |
| [160-64-measured-gain](results/160-64-measured-gain.json) | 64 | 264 | 7 | 8.524 | 16.59% | 24.77% | +0.067 |
| [161-32-measured-gain](results/161-32-measured-gain.json) | 32 | 136 | 7 | 11.005 | 17.94% | 26.75% | +0.073 |
| [166-64-long-demux](results/166-64-long-demux.json) | 64 | 264 | 7 | 7.444 | 14.83% | 21.49% | -0.081 |
| [167-32-long-demux](results/167-32-long-demux.json) | 32 | 136 | 7 | 9.890 | 16.01% | 22.99% | -0.043 |
| [168-32-long-demux](results/168-32-long-demux.json) | 32 | 136 | 7 | 10.309 | 16.07% | 23.06% | -0.045 |
| [169-32-post-tap](results/169-32-post-tap.json) | 32 | 136 | 4 | 9.390 | 20.50% | 31.09% | -0.010 |
| [171-64-raised-mask](results/171-64-raised-mask.json) | 64 | 264 | 7 | 7.702 | 15.96% | 23.35% | +0.013 |
| [172-32-raised-mask](results/172-32-raised-mask.json) | 32 | 136 | 7 | 10.256 | 17.35% | 25.19% | +0.046 |
| [174-32-posttap-normalized](results/174-32-posttap-normalized.json) | 32 | 136 | 4 | 8.781 | 16.00% | 24.13% | -0.193 |
| [174h-32-posttap-holdout](results/174h-32-posttap-holdout.json) | 32 | 136 | 4 | 8.784 | 17.24% | 25.85% | -0.035 |

## Destination-switch holdouts

These independent runs retain the loaded DFG waveforms and charge the modeled drive and propagation loss of the seven destination-demultiplexer switches. The six- and nine-millimeter electrodes suppress the native-clock RF cost. Each linked record identifies the calibration, matrix and input seed used for its complete optical replay.

| Record | Rows per step | Total nonlinear guides | fJ/MAC | RMS after one | RMS after two | Weakest gain, dB |
|---|---:|---:|---:|---:|---:|---:|
| [121-64-positive-trim-l9-w53.6667-p0.2-a1-t0-s545377-c7-n20](../output_demux/results/121-64-positive-trim-l9-w53.6667-p0.2-a1-t0-s545377-c7-n20.json) | 64 | 280 | 7.442 | 14.94% | 22.05% | -0.077 |
| [122-32-positive-trim-l9-w53.6667-p0.2-a1-t0-s545377-c7-n20](../output_demux/results/122-32-positive-trim-l9-w53.6667-p0.2-a1-t0-s545377-c7-n20.json) | 32 | 152 | 9.881 | 16.10% | 23.71% | -0.069 |
| [158-32-compact-b4-l6-w48-p0.2-a1-t0.08-s1024883-c7-n20-g9.5-slot128-e0.7](../output_demux/results/158-32-compact-b4-l6-w48-p0.2-a1-t0.08-s1024883-c7-n20-g9.5-slot128-e0.7.json) | 32 | 152 | 9.167 | 16.17% | 23.21% | -0.040 |
| [158-32-compact-b4-l6-w48-p0.2-a1-t0.08-s545377-c7-n20-g9.5-slot128-e0.7](../output_demux/results/158-32-compact-b4-l6-w48-p0.2-a1-t0.08-s545377-c7-n20-g9.5-slot128-e0.7.json) | 32 | 152 | 9.159 | 15.83% | 23.17% | -0.101 |
| [158-32-compact-b4-l9-w48-p0.2-a1-t0.08-s545377-c7-n20-g10.25-slot112-e0.35](../output_demux/results/158-32-compact-b4-l9-w48-p0.2-a1-t0.08-s545377-c7-n20-g10.25-slot112-e0.35.json) | 32 | 152 | 9.278 | 15.78% | 23.12% | -0.102 |
| [173-128-long-switch](../output_demux/results/173-128-long-switch.json) | 128 | 544 | 5.322 | 14.67% | 21.19% | -0.118 |

Each output coordinate contains eight independently weighted 128-element dot products. Every vector therefore performs 1,048,576 useful signed-real MACs at each layer. A 6.7 ns vector issue period corresponds to 149.25 million vectors/s and 313.01 TOPS when a MAC counts as two operations. The shorter input slot train listed in each receipt gives a scheduling bound; the matched figure also allows the shared pump and amplifier program to reset.

## Weight reuse

The 96-read pump audits repeat an identical post-amplifier optical probe at reads 1, 32, 64, and 96 with independent words between the repeats. Each of three spatial or temporal locations has four fixed native carrier buses.

The 64-row case changed its same-input field by at most 0.174% across probe reads. Its largest relative circulating pump change was 0.278%. [Selected-guide probe](reuse/65-64-gain-allocation.json)

The 32-row case changed its same-input field by at most 0.234% across probe reads. Its largest relative circulating pump change was 0.260%. [Selected-guide probe](reuse/66-32-gain-allocation.json)

## Signed-real compilation and dynamic range

The conjugate-pair code has real rank 128 per rail for every tested choice of one member of each pair. All 1,024 basis vectors of two independent dense matrices reproduce the requested signed-real outputs in the ideal calculation. The power-gain-limited 40 dB analytic PSA leaves a 0.01% field term from the attenuated quadrature. Actual finite-waveform error is measured separately above. [Basis, complete matrices and three-word fields](mirror-basis.json)

Concentration tests send a dense equal-magnitude signed input through a norm-preserving Householder matrix. Its first output has the same total energy concentrated into the indicated number of coordinates. The second matrix maps that bright state back to the original distributed signed vector. This measures amplifier dynamic range in both directions.

| Record | Bright output coordinates | Rows per step | fJ/MAC | One-stage field RMS | Two-stage field RMS | Weakest gain, dB |
|---|---:|---:|---:|---:|---:|---:|
| [31-128-validation](results/31-128-validation.json) | 1 | 128 | 7.00 | 87.31% | 89.26% | -19.84 |
| [32-64-validation](results/32-64-validation.json) | 1 | 64 | 10.04 | 87.76% | 89.44% | -20.01 |
| [51-64-single-coordinate](results/51-64-single-coordinate.json) | 1 | 64 | 10.28 | 87.65% | 89.18% | -20.02 |
| [52-128-single-coordinate](results/52-128-single-coordinate.json) | 1 | 128 | 7.54 | 87.31% | 89.28% | -19.77 |
| [60-128-fourth-focus](results/60-128-fourth-focus.json) | 1 | 128 | 7.14 | 75.24% | 85.46% | -13.68 |
| [62-128-sixteenth-focus](results/62-128-sixteenth-focus.json) | 1 | 128 | 8.43 | 56.11% | 79.40% | -7.57 |
| [129-64-spread-8](results/129-64-spread-8.json) | 8 | 64 | 7.88 | 62.08% | 71.61% | -9.36 |
| [130-32-spread-8](results/130-32-spread-8.json) | 8 | 32 | 8.72 | 66.39% | 69.12% | -9.37 |
| [131-64-spread-32](results/131-64-spread-32.json) | 32 | 64 | 7.88 | 34.05% | 48.99% | -3.62 |
| [132-32-spread-32](results/132-32-spread-32.json) | 32 | 32 | 8.72 | 41.01% | 49.67% | -3.60 |
| [133-64-spread-128](results/133-64-spread-128.json) | 128 | 64 | 7.88 | 16.80% | 25.54% | -1.19 |
| [134-32-spread-128](results/134-32-spread-128.json) | 128 | 32 | 8.72 | 27.75% | 33.22% | -1.00 |

A separate scan with independently noisy, depleted input and output PSAs resolves the saturation threshold with an ideal intervening matrix. For the 545377 seed, concentrating the total output energy on 8, 32, 128 or 256 coordinates gave 61.3%, 32.8%, 14.0% and 13.1% first-layer field error. [Restoration-only concentration scan](crest-probe.json)

## Repeating the input within a single weight packet

A 2×2 interferometer with a 41.67 ps differential delay makes two copies of the native word. Both output ports feed existing disjoint row groups. On the complementary port, the second copy of the weight pulse has the same phase reversal as the data. A three-copy variant uses balanced three-port optical interferometers and delays of zero, one and two words. The pump phase follows the phase of each data copy. The DFG therefore adds the same products in all three periods. These runs propagate the entire longer pump and charge the front amplifier and spatial distribution losses. The one-period receiving filter takes the place of the longer original collecting aperture.

| Record | Rows per step | Input-word copies | Matrix guides | fJ/MAC | One-stage field RMS | Two-stage field RMS |
|---|---:|---:|---:|---:|---:|---:|
| [111-64-two-word](results/111-64-two-word.json) | 64 | 2 | 264 | 7.26 | 18.35% | 27.75% |
| [112-32-two-word](results/112-32-two-word.json) | 32 | 2 | 136 | 10.08 | 20.53% | 31.54% |
| [113-64-two-word](results/113-64-two-word.json) | 64 | 2 | 264 | 7.50 | 18.30% | 27.66% |
| [114-32-two-word](results/114-32-two-word.json) | 32 | 2 | 136 | 9.17 | 20.08% | 30.80% |
| [141-64-triple](results/141-64-triple.json) | 64 | 3 | 264 | 10.00 | 14.65% | 23.01% |
| [142-32-triple](results/142-32-triple.json) | 32 | 3 | 136 | 12.87 | 14.85% | 23.31% |
| [143-64-triple](results/143-64-triple.json) | 64 | 3 | 264 | 9.82 | 14.67% | 23.25% |
| [144-32-triple](results/144-32-triple.json) | 32 | 3 | 136 | 11.80 | 14.84% | 23.48% |
| [154-128-native-only](results/154-128-native-only.json) | 128 | 2 | 528 | 6.47 | 15.97% | 23.70% |
| [155-128-native-only](results/155-128-native-only.json) | 128 | 2 | 528 | 6.47 | 16.06% | 23.31% |

## Model checks

The legacy finite solver and its explicit precompiled-mask path give the same physical field and weight pump energy on identical settings. Multiple receiving carriers are drawn from the same nonlinear trace. A separate fixed-QPM control confirms that shifting the grating center changes the physical response. [Solver controls](solver-controls.json)

Spontaneous photon checks use the adjoint of each fixed calibrated pump and include distributed loss. The samples cover the accepted native mode and its two immediate neighbours on three destination rails before the final passive reassembler. Finalists retain the reported scalar vacuum sensitivity for the loaded two-layer replay. [Sampled pump and noise receipts](noise/)

The time-dependent row-cavity screen replaces a rectangular averaging collector with coupled temporal capture and release. Coupler electrodes must fit within a round trip. Each shared 50 ohm electrode is charged for its simulated voltage waveform. The two-bin lossless control reduces exactly to the target dot product and its finite-electrode candidates show the RF cost of approaching that behavior. [Cavity screen](cavity-screen.json)

The energy boundary includes the delivered weight pumps, both amplifier pumps and RF switching. It assumes unit source efficiency. The fixed optical feed replenishes an external weight reservoir between reads. The 96-read audit assumes phase-stabilized returns. Source programming, active phase stabilization, package dissipation and sustained noise over a long chain of different matrices require separate characterization. All metrics are simulation results.

## Reproducing an individual result

From the repository root, run the following with NumPy and SciPy available. The configuration contains the random seed, material and return assumptions, clock, optical routing, and numerical resolution. The output includes both stage ledgers and source fingerprints.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python archive/rows-per-step-2h/system_replay.py \
  archive/rows-per-step-2h/replay/settings/117-64-holdout.json \
  /tmp/optical-rows-64-replay.json --workers 2
```
