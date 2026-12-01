# Comparing the spatial candidates

The interface carries one arbitrary signed-real matrix times one independent signed-real vector. Each coordinate is assigned to a physical waveguide, tooth, pulse envelope and phase reference. The next stage consumes the complete emitted field. A conjugating DFG implements the specified real map on its real code and conjugates quadrature errors. A second independent matrix exercises that property in the optical simulation.

## Useful work and occupied spectrum

One completed vector earns N² real MACs. Count two operations per MAC. The clock must include actual visits, resets, shared-resource contention, guards and any interleaved packet occupancy. Report MACs per physical data-guide traversal as N² divided by the sum of guide traversals. Report the number of independent pump spectra, simultaneously present teeth on each guide, occupied frequency span and physical router sizes. Physical transitions (e.g. two 5×5 devices) incur their own loss and area. Filling another port with a copy of an input does not increase matrix dimension.

In addition to fJ/MAC, report pJ/vector and fJ per output coordinate (N times fJ/MAC). This last comparison distinguishes a smaller price per output from the arithmetic amortization obtained simply by increasing the number of input terms in every row. Compare alternatives at the same width and similar precision wherever possible.

## Evidence at the optical port

Use independently supplied dense matrices and independent input vectors. First-stage full-packet field error measures the simulated optical waveform against the requested waveform inside the declared native time aperture. Native-only error measures its projection onto the legal carriers. Log off-aperture spill separately when available. Approximate checkpoints are 10% RMS on one stage and 15% on two independent stages. Report numbers on either side. Require a workable gain adjustment for replication and disclose the worst sampled local gain. A 0.1 dB shortfall merits a trim test. Average gain alone cannot bound distortion after many layers.

The candidate experiment also probes constrained orthogonal maps with bounded signed outputs that deliberately concentrate temporal power. An independent six-stage cascade tests accumulated distortion. A complete orthogonal input basis at normal brightness supplies an estimate of the empirical transfer and its singular range. The ideal arbitrary-matrix compiler and physical accuracy on a specified input ensemble are separate claims.

## Energy ledgers

The shared comparison uses 180,000 photons for one unit-amplitude optical coefficient, a 25 GHz native pitch, a projected weak nonlinear slope of 0.032/pJ in the matrix guide and 0.25 wall-to-pump efficiency unless stated otherwise. Use 96 independent reads of a prepared matrix in the reference repeated workload. Fresh optically prepared matrices require a complete pump launch. Independently test reduced nonlinearity, port/return losses, amplifier noise and at least one higher-noise operating point. Never credit a separately projected material coefficient as a measured full-system result.

Core energy includes the external replenishment energy for the returning optical pump, incremental restoring-amplifier work and output-band spontaneous-emission work as modeled. An unencoded restoration pump can persist across weight changes. A core fJ/MAC figure is still conditional on its temporal, optical and electrical assumptions. For each finalist with core cost e fJ/MAC and rate r Gvectors/s, the **total remaining static and driver power at a 10 fJ target** is (10 − e) × N² × r / 1,000 mW. Each additional mW costs 1,000 / (N² × r) fJ/MAC. A 50 Ω terminated 40 ps pulse at 1 V deposits 0.8 pJ at one load. Multiply by the number of loads actually driven and by the squared voltage ratio. A DC operating-point rail that includes gain generation replaces the already charged incremental SOA work. The equivalent headroom for that total SOA rail is larger by the incremental gain work already charged. Clock generation, full-band ASE, and weight preparation vary by implementation.

## Area objectives

Compare the largest arbitrary matrix on **one** layout, continuous useful TOPS/mm² and the aggregate throughput of whole copies in 50 and 100 mm², with unused area shown. Include stored-weight facet landings and optical loss. Off-chip fiber spools contribute to optical loss and delay while consuming no die area. Site and delay estimates without placed electrical routing, crossings, bend clearance or packaging are optimistic. Placement-sensitive examples must identify whether their clocks and losses refer to the same layout as the precision results.

## Fixed native spectral codes

For F physical teeth and d independent real coordinates on each rail, let U be the fixed isometry from the logical vector to the complex comb. The two-beam program realizes U W Uᵀ on the conjugate of its optical input. Since Uᵀ U* is the identity, this gives U W x for every real x. A rectangular code can put little power at the switching edges. Every area and throughput calculation uses the logical dimension. On H rails with L stationary guides per input/output pair, the H²L guides take F/L visits each. This yields d²/F useful MACs per physical matrix-guide traversal. Restoring guides earn zero additional MACs. The extra spectral degrees, clock time, photon occupation and source precision are still physical resources.

The sensitivity results also use an entire 3T optical time record. This captures emission and noise in the empty windows before and after the intended word. Report the one-period native error alongside that result when both are available. A normalized row-norm ensemble of dense matrices is a reproducible operating point. Power-matched basis tests and signed outputs that deliberately concentrate the optical field measure other parts of the supported input space.
