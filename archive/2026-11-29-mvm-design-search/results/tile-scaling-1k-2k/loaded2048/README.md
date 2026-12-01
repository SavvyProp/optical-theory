# Loaded 2,048 × 2,048 stationary DFG bank

The nine-rail finalist projects 1.006 fJ/MAC at 1,295 TOPS on 1,375 mm², with 10.58% first-stage RMS on eight independent random inputs. The 16-rail design completes a separate 96-vector optical-residence test at 1.378 fJ/MAC including both cold pump fills, with 9.98% first-stage RMS. Both use the scalar DFG conversion model and 1 V switches. A legal concentrated input and orthogonal matrix drives the 16-rail design far outside this random-input precision range.

A native field has 16 spatial rails, each with 128 real coordinates in a fixed orthogonal subspace of 132 tones at 24 GHz. The signal port, polarization, signed-quadrature chart, clock, envelope and grid repeat at the output. Each of the 256 rail pairings has its own programmable dense block. With three waveguides per block, each guide makes 44 useful visits. The cost is 768 matrix guides and 16 output restoration guides. The 267 available pump addresses occupy a 6.384 THz span per guide. The modeled area is 2,980.99 mm², including the stationary tile sites and on-chip terminal optics. External fiber storage and layout closure are outside this area. One native vector issues every 3.75 ns, or 2,236.96 TOPS at two operations per real MAC.

Two independently generated 2,048 × 2,048 real Gaussian matrices were row-normalized, compiled, and driven by independent bounded uniform input vectors. Each input's complete, noisy output optical field over a three-word time aperture directly drives its second MVM. Error divides total squared waveform error by total ideal optical energy. Local gain projects the clean restored field onto the ideal result of applying the current matrix to the actually received input. This projection can conceal distortion, so the waveform errors accompany every gain.

| Control or finalist | W operating mode | First-stage full RMS | Cascaded full RMS | Min local gain by stage (dB) | First-stage fJ/MAC |
|---|---|---:|---:|---:|---:|
| Three-guide 30 dB, no finite-window fit, 3 vectors | One resident W per stage | 49.82% | 82.93% | +2.008 / +0.721 | 5.887 |
| Six-guide 30.3 dB, 2 fit iterations, 3 vectors | One resident W per stage | 37.04% | 60.01% | +1.466 / +0.641 | 10.150 |
| Nine wider rails, four guides, 33 dB, 2,048 native coordinates | One resident W per stage | 26.51% | 42.86% | +0.998 / +0.563 | 2.989 |
| Three-guide 39 dB, two fit iterations, 6 vectors | One resident W per stage | 9.36% | 12.86% | +0.021 / −0.014 | 1.369 |
| Three-guide 39 dB, two fit iterations, 2 vectors | Independently reprogrammed W on each call | 9.26% | 12.85% | +0.062 / +0.030 | 3.277 |

The shorter resident trials price one physical W fill and 95 observed typical top-ups. The six-vector trial stored 36.71 nJ electrical for the first W and supplied 2.448 nJ electrical per subsequent vector. Its representative R96 per-vector breakdown is 2.805 nJ for W, 1.212 nJ for the optical restorer and 1.725 nJ for the 1 V gate electrodes. The fresh trial used the direct optical-weight source on every vector, at about 10.81 nJ electrical. The 39 dB restorer cost in these two comparisons averages one 3.963 nJ fill and subsequent 1.210 nJ refills over 2,048 vectors, independent of W changes. A two-call cold-to-stop fresh workload adds about 0.328 fJ/MAC to the quoted fresh operating cost. The weight source assumes shaped combs are supplied, with 25% pump wall efficiency. Arbitrary loading of 4.19M coefficients, external comb writing, electronic controls and package power are unpriced.

At 39 dB target restoration, the compiler uses weaker DFG matrix drives to suppress excess local nonlinear interaction. Two digital finite-window solve iterations per independent block correct the linear optical transfer. The selected gain is a hardware projection above the inherited 31 dB design cap. The DFG coupling slope is 0.032/pJ normalized to 25 GHz, four times the original reference. The finite 11.33 mm pumped terminal simulation includes distributed walkoff, dispersion, depletion, phase error and quantum noise. Uniformly small-signal or arbitrary-level restoration across a manufactured multiterahertz port remains unverified.

The heterogeneous output-rail screens compare four independent output rails, each receiving the entire input, per trial setting. A brighter 180,000-photon native field and 5.5 mm terminal produced 7.52% first-stage error at 39 dB and 7.17% at 42 dB on three inputs of one training matrix. These results alone do not qualify a two-stage complete device.

## Reproduction

Run from this directory with NumPy and SciPy installed and the repository's C compiler available.

```sh
OPENBLAS_NUM_THREADS=2 python full_fields.py --name balanced-held6 --calls 6 --fit-steps 2 --gain 39 --cap 39.2 --trim 0 --excess 0 --seed 710371
OPENBLAS_NUM_THREADS=2 python full_fields.py --name balanced-fresh2 --calls 2 --fit-steps 2 --gain 39 --cap 39.2 --trim 0 --excess 0 --fresh --seed 731921
OPENBLAS_NUM_THREADS=2 python full_fields.py --name balanced-focused --calls 2 --fit-steps 2 --gain 39 --cap 39.2 --trim 0 --excess .04 --operator-focus --adaptive --seed 735121
```

The reference uses complex128, a 4F samples/word FFT grid, all 256 blocks and three distributed wave-mixing slices. The long-residence site solver uses the same floating point operations on independent physical guides in complex64 with single-precision FFTW and fresh Gaussian vacuum and timing samples. Its output combines coherently before the archived complex128 terminal solver. The random generators use independent draws. Against the archived double implementation, each of three consecutive noiseless depleted launches on 132-tone fields reproduced the complete precascade field to 1.3 × 10⁻⁶ relative RMS and the pump charges to below 2 × 10⁻⁹. `validate_flow.py` reproduces this check.

## Concentrated orthogonal challenge

A bounded ±1 input and a real orthogonal Householder matrix place the entire ideal output energy on one rail, in the native code. A second reflection reverses the mapping. The archived double-precision solver with adaptive matrix RK resolves the concentrated field. Across two independent noise draws, the first- and second-stage waveform errors were 208.66% and 218.55% with minimum sampled local gains of −20.10 and −11.37 dB. The Gaussian independent-vector statistics above therefore apply to a specific operating distribution. For this legal counterexample, 20.05 pJ of ideal signal is packed into one rail, 50% within 0.237 ps and 90% within 0.552 ps. Each rail starts with a 42.45 pJ optical restorer pump distributed over a 41.67 ps word plus guard; the guide has 1.86 ps of pump-to-low-band walkoff.

## Additional physical operating points

- Restricting the terminal small-signal target to 31 dB while choosing the independently adjustable matrix drive for a 32.5 dB linear normalization gives 3.585 fJ/MAC at 96-vector residence. Over five held inputs the first-stage RMS was 17.61%, and the two-stage RMS was 25.05%. The minimum sampled local gains were −0.161 and −0.190 dB. See [capped31-compensated.json](capped31-compensated.json).
- Four guides in each of 256 tiles, 33 visits, a 42 dB target, 180,000 photons/coordinate and 5.5 mm pumped terminals give 7.97% first-stage and 11.11% two-stage RMS on eight new inputs and two new matrices. The sampled minimum gains were +0.164 and +0.112 dB. The estimated R96 cost is 2.130 fJ/MAC, with 1.710 nJ W pump, 5.076 nJ output pump and 2.148 nJ gates per vector. The two-stream timing calendar gives 2,876.09 TOPS on 3,877.24 mm². See [bright4-precision.json](bright4-precision.json).

The timing rate assumes the geometry scheduler's interleaved, nonoverlapping pulse slots. The waveform runs follow one delivered optical packet at a time. Concurrent residual optical cross-slot interference and final routed mask layout remain device-level verification steps.

The long chronological simulation and the independent compact nine-rail tests can be regenerated with the following commands. All 96 weight reservoir returns in each stage are propagated. The bright compact source rounds the actual guide-local complex pump coefficients to signed 8-bit I and Q, with one fixed scale per guide over its complete sequence.

```sh
OPENBLAS_NUM_THREADS=1 python full_fields.py --name balanced-R96-site --lanes 3 --calls 96 --fit-steps 2 --gain 39 --cap 39.2 --excess .04 --trim 0 --seed 751421 --float-flow 4
wide=(--rails 9 --d 228 --teeth 232 --pitch 13.5 --width 2048 --rail-widths 228 228 228 228 228 228 228 226 226 --clock 219.5 --lanes 4 --fit-steps 4 --gain 41 --cap 41.2 --excess .025 --trim 0 --bright 60000 --opa-length 11 --bits 8 --float-flow 2)
OPENBLAS_NUM_THREADS=1 python full_fields.py --name wide-41 --calls 8 --seed 734817 "${wide[@]}"
OPENBLAS_NUM_THREADS=2 python full_fields.py --name wide-41-fresh --calls 2 --fresh --seed 745357 "${wide[@]}"
```

## Compact nine-rail alternative

At 2,048 dimensions seven rails carry 228 native coordinates and two carry 226, on the same 232-tooth, 13.5 GHz grid. Each of 81 rail pairs has four DFG guides, each visited 58 times, for 324 matrix guides and nine pumped output guides. The H9 assignment delivers 223.20 useful MACs per matrix-guide traversal. With 467 available pump addresses the occupied span is 6.291 THz. The 6.47525 ns issue interval gives 1,295.49 TOPS and 0.942 TOPS/mm² on 1,374.86 mm². This uses the projected 41 dB small-signal gain target, 60,000 photons per logical coordinate and an 11 mm restoring guide.

An eight-vector hold on independent dense stage matrices gave 10.58% and 14.96% waveform RMS with local-gain minima +0.200 and +0.163 dB. The equal-cost two stages each gave 1.006 fJ/MAC at the R96 weight/2,048-read restorer operating point. The W pump filled at 21.756 nJ and topped up at 1.451 nJ; spread over 96 vectors, the mean is 1.662 nJ per vector. The output pump required 1.334 nJ per vector on its long operating schedule and the 1 V gates 1.223 nJ. Cold-starting both reservoirs and stopping after exactly the eight physically tested inputs gives 1.652 fJ/MAC. [Compact eight-input physical replay](wide-41.json)

## Measured 96-vector residence

All 96 independent vectors traversed each of two independently drawn dense 2,048 × 2,048 matrices, using the 16-rail, three-guide design, 39 dB target gain and +0.04 dB output-pump adjustment. The complete field at the first output supplied the second input. Charging the actual cold W and output-pump fills on input 1, and the actual supplements on inputs 2–96, gives 1.3778 and 1.3781 fJ/MAC for the two stages. With the output pump held on its independent 2,048-read schedule the same measured W residence gives 1.3712 and 1.3715 fJ/MAC. The fully cold W fills were 36.704 and 36.719 nJ electrical, followed by 2.447 and 2.448 nJ per call. Each output-restorer bank required 3.999 nJ on its first call and 1.221 nJ thereafter. Gates used 1.725 nJ per vector. The full-record relative RMS values were 9.979% and 14.026%, worst individual vector errors were 10.48% and 15.21%, and the minimum sampled local gains were +0.149 dB and +0.115 dB. The last vector's relative errors were 10.13% and 14.18%. [Every measured vector and pump charge](balanced-R96-site.json)

On the matched nine-rail fresh workload, each stage received a new independent 2,048 × 2,048 Gaussian matrix on each of the two calls. Electrical launch of the shaped direct weight comb cost 6.402–6.404 nJ/vector. With the output pump on its long independent schedule, the two stages cost 2.1362 and 2.1364 fJ/MAC. Charging the actual 4.426 nJ cold terminal fill on the first call and the 1.332 nJ top-up on the second gives 2.5046 and 2.5048 fJ/MAC. The first-stage and cascaded error were 10.62% and 15.50%, with minimum sampled coherent gains +0.269 and +0.240 dB. [Fresh two-vector optical replay](wide-41-fresh.json)
