# Full-field 1024 × 1024 stationary DFG tests

Each stage compiles a complete real matrix into coherent Hankel–diagonal sums between every spatial input/output rail pair. A rail carries a frequency-multiplexed, Hermitian comb. Two independently programmed stages are connected by their optical fields, including out-of-window tails. The precision test compares the waveform after each stage against the same native encoding of the ideal arithmetic result. The random benchmark draws independent Gaussian coefficients and normalizes each matrix row to unit Euclidean norm.

For equal-width rails, [run.py](run.py) uses the archive’s [physical waveform and restoration test](../../spatial-awgr-4h/parametric/stationary_edge.py). [fast_native.py](fast_native.py) groups mathematically equivalent Fourier half-steps and uses dense contractions for the finite-envelope compiler. [The equivalence check](fast-native-check.json) compares the accelerated arithmetic to the archive implementation on two full smaller devices. [mixed.py](mixed.py) generalizes the two-stage test to different logical widths on the same comb grid and size. It applies an orthonormal embedding to each rail. Both implementations keep the time-ordered residual pump, leakage, jitter, vacuum, finite gate edges, three-wave depletion and a physical parametric output restorer. A small offline model probe batch predicts the optical return for each new matrix.

[summary.json](summary.json) collects the reported operating points. The source JSONs retain the full configuration and each independently seeded run. To rebuild the summary, run `python summarize.py` in this directory. To replay a named case, use the settings in its `options` object as `run.py` arguments. Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`. Simulation requires the numeric environment used by the repository’s parametric solver.

## Energy and geometry conventions

- Each dense stage performs 1,048,576 useful real MACs. TOPS counts two operations per MAC. The arithmetic denominator discounts the unused edge coordinates on each rail.
- `with_1V_gates_fj` charges the input matrix pump, the output restoring pump and finite 1 V/50 Ω gate windows. Resident rows use a weight fill every 96 vectors and a restoring pump fill every 2,048 vectors. For a short test this energy uses observed cold and reused injection costs with those specified residence times. Fresh rows replace both independently programmed dense matrices every vector while maintaining the output pump.
- `finite_run_with_1V_gates_fj` also charges the actual first fill of each matrix pump and the output pump over exactly the reported calls. The difference is substantial for two or six calls.
- The scalar DFG interaction slope is 0.032/pJ unless the run sets 0.008/pJ. Physical output restoration uses the archive’s finite-length three-wave PPLN model and a 25% pump wall efficiency. A higher programmed restoration gain is explicitly priced in that model. The complete matrix tiles use a scalar DFG transfer response in this series.
- Occupied optical area and issue rate use the archived packed-part geometry and interleaving calendar. Off-chip fiber weight storage, off-chip calibrated programmable weight sources, their drivers, continuous control power and electronics beyond the modeled gate windows require separate budgets. The calculated issue rate assumes optical isolation of scheduled streams. The two-stage large-matrix field test follows successive vectors through a single packet occupancy at each visit.
- The two-layer RMS is cumulative. Each layer’s minimum coherent gain compares its clean output against the ideal linear transform of its actual input field. Certifying the minimum singular value would require a worst-case test at the specified power.
- The optional `--bits` setting applies signed I/Q quantization to the actual occupied pump teeth at each guide after matrix compilation. Its electrical programming energy is outside the figures.

## Selected full-width results

Each pair of errors spans the full three-period optical record after one and two distinct matrices. The energy column uses the stated residence of both pumps. The reported area covers one MVM stage.

| Source case | DFG guides + restoring guides | Optical area (mm²) | Scheduled TOPS | fJ/real MAC | RMS after one → two stages | Lowest measured local gain |
|---|---:|---:|---:|---:|---:|---:|
| [Five rails, three guides/tile](wider5-41.json), 8 random vectors, 8-bit weights | 75 + 5 | 365.3 | 274.1 | 1.094 | 9.28% → 12.60% | −0.100 dB |
| [Same five-rail tile at the original DFG slope](wider5-41-archive.json), 4 random vectors | 75 + 5 | 365.3 | 274.1 | 1.716 | 9.2% → 12.3% | −0.046 dB |
| [Same five-rail hardware, fresh matrices](wider5-41-fresh.json), 3 matrix changes per stage | 75 + 5 | 365.3 | 274.1 | 1.686 | 9.1% → 12.3% | −0.109 dB |
| [Five rails, two guides/tile](compact50.json), 6 random vectors, 8-bit weights | 50 + 5 | 240.4 | 91.8 | 1.091 | 10.57% → 14.85% | +0.095 dB |
| [Five rails, two-guide tile with two interleaved streams](compact50-fast.json), 4 random vectors, 0.19 dB/lap | 50 + 5 | 245.5 | 156.8 | 1.489 | 16.26% → 25.74% | +0.381 dB |
| [Eight rails, two guides/tile](held39x2.json), 16 random vectors, 8-bit weights | 128 + 8 | 534.7 | 375.6 | 1.215 | 8.98% → 12.28% | −0.115 dB |
| [Same eight-rail hardware, independent chronological holdout](held96at39x2.json), 96 random vectors | 128 + 8 | 534.7 | 375.6 | 1.215 | 9.10% → 12.21% | −0.149 dB |
| [Same eight-rail hardware, fresh matrices](cold39x2.json), 3 matrix changes per stage | 128 + 8 | 534.7 | 375.6 | 2.127 | 9.01% → 11.87% | +0.015 dB |
| [Same eight-rail tile, shared output pump per two rails](serial39x2g2.json), 4 random vectors | 128 + 8 | 546.8 | 375.6 | 1.027 | 10.44% → 14.32% | −0.338 dB |
| [Shared output pump per four rails, retuned](serial41x2g4-unity.json), 6 random vectors | 128 + 8 | 556.4 | 375.6 | 0.931 | 15.37% → 21.26% | −0.218 dB |
| [Eight rails, three guides/tile](higher3.json), 6 random vectors, continuous weights | 192 + 8 | 799.8 | 559.2 | 1.473 | 8.23% → 11.31% | −0.150 dB |
| [Eight rails, three guides/tile, original terminal cap](hold3.json), 96 consecutive vectors | 192 + 8 | 799.8 | 559.2 | 2.326 | 11.27% → 15.55% | −0.061 dB |
| [Eight rails, four guides/tile](throughput39x4.json), 4 random vectors, 8-bit weights | 256 + 8 | 1,029.4 | 719.0 | 1.520 | 8.50% → 11.44% | −0.0002 dB |

The compact native code has five rails of 206, 206, 204, 204 and 204 real coordinates on 210 teeth at 15 GHz. Each nonlinear guide has 423 addressable weight teeth including finite-envelope guard tones. The three-guide tile uses 70 visits per guide. The two-guide tile uses 105. The eight-rail code uses 128 real coordinates on 132 teeth per rail at 24 GHz and 267 pump addresses per guide.

At eight rails and two guides per tile, physically propagating all 96 calls costs 335.8 pJ for the matrix pump, 605.9 pJ for the output restorer and 332.3 pJ for switching per stage and vector. Cold-filling the output pump for exactly these 96 calls costs 1.228 fJ/MAC. Cold-filling both systems for just three vectors, each using a fresh matrix, costs 2.564 fJ/MAC.

For the eight-rail two-guide example the worst ideal, all-basis-plus-exterior residual across the 128 independently compiled tile programs of the two stages is 2.80 × 10⁻¹⁵. The largest weak-system condition number is 1.000000000000064. The optical input code has an isometry residual of 1.61 × 10⁻¹³. The percent-level loaded errors in the table arise after physical propagation. [Per-block audit](higher2.json)

The five-rail 41 dB restoration program launches a nominal 71.4 pJ optical pulse of approximately 1.0 W peak into each 11.33 mm output guide. The eight-rail, 39 dB point uses 42.1 pJ and 0.90 W per rail. The pulse energy traversing the guide includes the recirculated light. The tabulated wall energy charges initial fill, coherent top-up, delivery efficiency and coupling. Serial sharing routes this same pump through separate outputs in succession and pays for input/output signal deskew. [Restoring-pulse audit](pump-peaks.json)

An adversarial pair of normalized orthogonal Householder matrices maps bounded sign vectors to other bounded sign vectors. The generated waveforms have 16.8× peak-to-average intensity. On the same eight-rail 39 dB hardware the errors rise to 69.5% and 158.6% at two RK steps per matrix slice. Reducing the input photon count by 16× still gives 78.1% and 255.9%. These tests limit precision claims to a declared input and matrix class. [Full-brightness field replay](focus39x2.json) · [Reduced-brightness replay](focus39-dim.json)
