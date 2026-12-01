# Native multi-bus MVM with a fixed signal–idler delay

A bank of `B = Hm` DFG guides implements an arbitrary dense real `N × N` operator on `H` independent external waveguides. Each external waveguide carries `F = m²d` simultaneous comb teeth at the same frequencies and fixed optical phases, so `N = HF`. The output is an identically ordered set of `H` waveguides and `F` teeth. Frequency `f` on two different buses represents two independent real coordinates. A following stage directly accepts the emitted optical field. All weight spectra are prepared external optical inputs.

1. On each external input bus, one passive `1→m` wavelength demultiplexer forms residue groups `a`. A working group nominally contains the `md` teeth `a + mj`. A partial `1→g` sorter, where `g` divides `m`, followed by balanced passive copies and fixed delays, is another implementation. A full sorter limits the incident frequencies per working rail. A partial sorter trades spectral selectivity for spatial phase encoding. The full mathematical and physical tests use the actual complex transfer of the chosen sorter.
2. Put the `Hm` working groups on a fixed neighboring-site ring. Number site `s = Hq + o` with local guide `q` and output bus `o`. Number source group `c = Ha + i` with input bank `i`. Every site accumulates its idler locally. On each active lap a guide mixes its entire incoming comb with its independently programmed pump packet. Signal light moves one site forward. The source and idler return paths differ by **`T/N` per lap** for `T = 1/Δν`. A 40 ps, 256-wide design needs 0.15625 ps of differential flight or 21.3 µm at group index 2.2. The accumulated signal drift stays below `T/m` during all active visits.
3. Each output bank combines its `m` idler guides on a broadband passive optical star, with the physical `1/√m` field normalization included. One native optical amplifier, analog bandpass and release aperture per output bank complete the handoff. The input two-copy splitter, delay and timed merger are charged once per input bus. Every non-negligible raw frequency participates in subsequent DFG return visits before the star.

For source residue `a` and output site `s`, the visit numbers are `t = ((s−c) mod Hm) + Hmℓ` for `ℓ = 0,…,d−1`. Input tone `f` acquires phase `exp(2πi f t/N)` when it is conjugated in DFG. At fixed source and output bank, `(t/H) mod md` runs over every one of the `md` integer Fourier indices after a common fractional shift. The `m` spatial sites and `d` tours consequently form a full Fourier basis over the `md` input frequencies in that residue. For each pump sum `u`, the compiler specifies every desired `W[u−f,f]` in band and zero for the exterior idlers. It performs this solve separately for each pair of independent buses. The complete system therefore programs all `N²` coefficients including all cross-bus blocks. Fabricated static scattering, finite switch apertures and a frequency-dependent phase-matching factor can enter the mask solve. [Program](walk_program.py) · [Independent programmed-spectrum propagation and exterior audit](basis_audit.py) · [All-basis results](bank-basis-checks.json)

| Quantity | Count |
| --- | --- |
| External optical data paths | `H` native buses in and `H` out |
| Independent spatial coordinates at each frequency | `H` |
| Distinct data frequencies per bus and across all buses | `F` |
| Pump-grid frequencies per source, before optional guard lines | `2F−1` |
| Physical DFG interaction sites | `Hm` |
| Active visits per site and vector | `Hmd = N/m` |
| Total active guide transits per vector | `H²m²d` |
| Useful real MACs per active guide transit, averaged over the entire computation | `F` |
| Optical dark-clear guide transits per vector | `Hm` |
| Physical demultiplexers | `H` on ingress for `g > 1`, each at most `1→8` |
| Optical output amplifiers and broadband star combiners | `H` of each |

The gain correction reported for early AWGR panels in this directory applies to the imported Monarch tile replay. This native-bus implementation computes every sampled local gain directly as `20 log10` of the full-field amplitude projection. [Stored native-bus replay](banked_star.py)

The geometry includes the input copy cells, signal and idler register areas, nonlinear guide, four mode and pump coupling structures per guide, two exchange cells per site, phase trims, output star and SOA, monitoring, external pump facet landings and dedicated access corridors. Fiber weight return paths are external. The signal schedule explicitly checks the extended working pulse and its changing time of arrival against adjacent live vectors and the dark clear. A width obtained using only placement areas needs a loaded optical validation because increasing `N/m` increases return loss, phase sensitivity and first-vector latency. [Geometry, clock and driver ledgers](bank_geometry.py) · [Selected component ledgers](bank-selected-ledgers.json)
