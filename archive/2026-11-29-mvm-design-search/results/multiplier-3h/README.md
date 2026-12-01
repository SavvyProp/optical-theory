# General optical matrix multiplication · three-hour search

Updated 2026-11-26T12:15:08+00:00. Search window 2026-11-26T06:10:04+00:00 to 2026-11-26T09:10:04+00:00.

Numerical status **numerical_interrupted**. The eight workers have logged **141,362** evaluated configurations and **0** evaluation errors. This includes analytical controls and numerical propagation.

**208** saved architecture proposals, revisions and reviews of measured probes across the investigations and Codex sessions. The successive-session launcher is **finished** (round 19). Each receipt distinguishes a completed proposal with numerical rows from an incomplete attempt.

The primary workload is arbitrary dense W×X. Each real R×K by K×B product receives RKB useful MACs. New weights and reuse across independent columns are distinct cost cases. [Brief](research-brief.md) · [Worker status](numerical/status.json) · [Successive agent rounds](agent-rounds/status.json)

[Final comparison](comparison.md) · [Comparison status](comparison-status.json)

The last result from the shared eight-worker sweep was recorded at 2026-11-26T08:49:09+00:00. Its exit cause was not recorded. The Hankel, SFG and DFG/FWM investigations continued to the deadline.

## Recent architecture evidence

- [Parallel SFG Toeplitz partials with fixed signed receiver permutations](semantic/reviewed-rounds/round-0019.json)
- [Price the physical rate and control headroom left by real multi-column QND candidates](semantic/hankel/proposal-075.json)
- [Coherently seed the returned shaped comb through an impedance-matched passive coupler over actual independent matrix columns](semantic/hankel/proposal-071.json)
- [Propagate all six optical envelopes through finite differential group delay and dispersion inside the nonlinear guide](semantic/hankel/proposal-076.json)
- [Dimension-optimal contiguous two-column mirror weights for every even square width and loaded source-energy Pareto sweep](semantic/dfg-fwm/053.json)
- [two-physical-real-ports-with-coherent-twin-rail-read](semantic/sfg/057-two-physical-real-ports-with-coherent-twin-rail-read.json)
- [polarization-packing-with-metered-native-gain](semantic/sfg/058-polarization-packing-with-metered-native-gain.json)
- [Hold a single resident-QND operating point fixed on new matrix seeds, rank-deficient and ill-conditioned maps, and legal high-crest input](semantic/hankel/proposal-074.json)
- [Six-slot, three-phase native-comb row-pair receiver](semantic/reviewed-rounds/round-0018.json)
- [Choose a per-W one-bit Gray order to minimize accumulated optical power while preserving every nominal Hankel product](semantic/hankel/proposal-073.json)
- [Stochastic loaded six-field QND, including retained weight phase noise over real independent columns and both physical MVM stages](semantic/hankel/proposal-072.json)
- [Fixed comb-tooth pruning for the two-column full-Hankel mirror construction through common graph roots](semantic/dfg-fwm/052.json)
- [Sign-alternating nonlinear domain echo for unwanted SPM/XPM in the native compound-FWM Stokes multiplier](semantic/dfg-fwm/050.json)
- [two-real-columns-per-native-iq-packet](semantic/sfg/056-two-real-columns-per-native-iq-packet.json)

## Fresh-weight numerical screening

These single-stage screening results share 1× reference conversion, 1 Gvector/s, ±√3 input headroom, ≤6.5 THz pump span and ≤10% dense RMS. Detector/writer models and all-optical cascades require separate handoff validation.

| Width | Pump cap | Lowest screened fJ/MAC | Guides | Dense RMS | Candidate |
|---:|---:|---:|---:|---:|---|
| 128 | 64 | 28.05 | 64 | 9.87% | 2x64 row SFG, same-pump-grid signed strip sum with split I/Q idler (d2ce60ea8312a6fa) |
| 128 | 128 | 13.76 | 16 | 9.32% | SFG circular convolution with two-band signed readout (eb9efb2ac8c7b578) |
| 128 | 256 | 13.76 | 16 | 9.32% | SFG circular convolution with two-band signed readout (eb9efb2ac8c7b578) |
| 128 | 516 | 9.16 | 16 | 9.85% | 8-row SFG iq straight (e441c9e0179d93cf) |
| 256 | 64 | 18.45 | 128 | 9.83% | Single circular SFG with local charge accumulation (991697a8b72cb2ef) |
| 256 | 128 | 12.95 | 64 | 9.25% | Single circular SFG with local charge accumulation (48b5d73bb2af7ae0) |
| 256 | 256 | 9.03 | 32 | 9.78% | Single circular SFG (ad3d43fac6df205c) |
| 256 | 516 | 6.26 | 32 | 9.43% | Two interleaved circular SFG programs (039981eab3c7c193) |

[Independent numerical validation](numerical/verified.csv) · [Validation summary](numerical/verification-summary.json)
