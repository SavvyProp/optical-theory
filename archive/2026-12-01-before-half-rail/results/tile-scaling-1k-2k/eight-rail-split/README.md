# The 1024 × 1024 eight-rail optical multiplier

The multiplier accepts 1,024 signed-real coordinates, applies an arbitrary dense real matrix, and emits the result on the same eight-rail optical comb format. It partitions the matrix into 64 independently programmed 128 × 128 blocks. Each block uses two periodically poled nonlinear guides to process its even and odd input frequencies in parallel. [Array schematic](../../../design/eight-rail-training/array.svg)

## Optical interface and array

| Parameter | Eight-rail, two-way design |
|---|---|
| Input and output | 8 spatial rails, each encoding 128 signed-real coordinates on 132 teeth at 24 GHz spacing |
| Matrix guide count | 64 blocks × 2 guides = 128 guides, plus 8 independently pumped output restorers |
| Operation of each parity guide | 66 input teeth contribute to all 132 output teeth |
| Weight program | 66 pump packets per guide, each with 267 addresses including 4 spectral guards, spanning 6.384 THz |
| Shared row output | 16 phase-aligned fields per output rail, followed by one phase-sensitive optical amplifier |
| Useful work per vector | 1,048,576 real MACs across 8,448 matrix-guide visits, or 124.12 MACs per guide visit |

Each input rail has one Mach–Zehnder interleaver. Its 20.83 ps differential delay sends alternating input teeth to opposite ports. Each parity then fans out to the eight destination blocks. Each block emits two full-width partial results, so an output row sums contributions from all eight input rails.

## Forward DFG multiplication

[Component schematic of one 128 × 128 cell, from the even/odd interleaver to the shared row amplifier](../../../design/eight-rail-training/cell-128.svg)

For output tooth $k$ and an input tooth $j$ belonging to parity $r$, difference-frequency generation (DFG) selects the pump tooth $p=k+j$. At visit $m$, its complex field $P_{r,m}[p]$ sets the Hankel coefficient on that antidiagonal. The extra delay in the signal return produces the column-dependent Fourier phase. In the calibrated ideal field convention, one guide accumulates

$$
Y_r[k]=\sum_{m=0}^{65}\sum_{j\bmod 2=r}P_{r,m}[k+j]\,
             \exp(2\pi i m j/132)\,\overline{X[j]},\qquad 0\le j,k<132.
$$

The 66 Fourier phases distinguish the 66 input columns in one parity. Programming the separate pump packets therefore sets independent coefficients along an antidiagonal despite their shared sum frequency. Adding the two parities recovers the block product on the signed-real encoding. The ideal compiler was checked independently of the optical error estimates. [Parity compiler and basis checks](../../../archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/geometry/ideal_checks.py)

### Timing and pump residence

The component drawing uses separate returns for the input and accumulated partial result. An additional 0.31566 ps of input delay per visit implements the phase ramp. A trim in the partial-result return aligns successive additions. The input and partial-result switches load the new vector and release the accumulated output after 66 visits.

Each of the 128 guides has its own **770 nm recirculating weight-pump loop** in external fiber. It holds 66 time-addressed packets on the same 267-address frequency grid. At visit $m$, a timed Mach–Zehnder tap sends some or all of packet $P_m$ to the guide’s pump-add coupler. Any untapped field stays in the fiber bypass. The pump-drop coupler extracts the residual after DFG, and a fiber stretcher aligns its phase with the bypass at the return coupler. A separate coupler admits a coherent refill field to make up loss. Loop gain, phase trim and the fiber delay bring slot $m$ back to the tap for visit $m$ of a later independent vector. [Weight-pump loop schematic](../../../design/eight-rail-training/weight-memory.svg)

The inference estimate of **5.85 fJ/MAC** used a **full read tap** and coherent refill, with the initial weight load amortized over 96 vectors. A partial tap is an option on the same circuit. The reported number uses the residual recovered from the guide with the bypass dark. [Archived read-tap setting and pump-return model](../../../archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/README.md)

## SFG weight update

[Component schematic of the SFG write, from the saved input and row error to the extracted weight correction](../../../design/eight-rail-training/cell-update.svg)

For a real input $x$ and supplied output gradient $g$, the ideal update is $W' = W-\eta g x^{\mathsf T}$. During a later write frame, the same two guides mix a saved, phase-ramped input with the full output-error comb by sum-frequency generation (SFG). Each guide receives its own input parity and all 132 error teeth. The forward return paths are isolated.

For input tooth $j$, error tooth $k$ and slot $m$, the generated field contributes to weight tooth $k+j$ with Fourier phase $\exp(-2\pi i m j/132)$. A wavelength-selective coupler extracts that field near 770 nm. The entire resident weight packet bypasses the guide during the write. The fiber bank’s write coupler adds the signed SFG correction to the matching slot, and the updated packet $P'_m=P_m+\Delta P_m$ recirculates. Subsequent coherent refill must track that updated complex field.

## Finite electrical switch drives

The full-array inference replay used 9 mm RF electrodes, a 200 ps lap, two interleaved vector streams, a common modal return and one 6.5 mm output restorer per rail. It assumed a projected scalar DFG conversion slope, 43 dB nominal output restoration, continuous pump coefficients and 150,000 photons per native unit. Twelve held-out inputs traversed two independently programmed dense matrices in succession. The emitted optical field from stage one directly drove stage two.

| Quantity | Full-array inference simulation |
|---|---:|
| Steady issue interval | 6.7 ns, or 149 million vectors/s |
| Useful throughput, counting two operations per MAC | 313 TOPS |
| Electrical energy per MAC, matrix pump costs averaged over 96 vectors | 5.85 fJ |
| Full optical field RMS error, one / two stages | 10.28% / 14.12% |
| Minimum sampled local gain | −0.068 dB |
| Occupied optical area with the inference model's common return | 773 mm² |

The energy estimate starts at prepared optical weight ports. It covers modeled switch drive, pump delivery and output restoration. External weight synthesis, static control and clock distribution would add to this budget. The random dense test establishes accuracy for its sampled distribution. A separate concentrated-field stress test gave substantially larger errors. [Held-out operating point](../../../archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/rf9-selected-heldout-L2.json) · [Concentrated-field test](../../../archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/loaded1024/focus39x2.json)

## Trainable layout and material assumptions

For the trainable layout with 0.75 mm active guide sections, the occupied optical area estimate is **1,352 mm²**. Allocating separate delay spirals with 80% fill gives **2,018 mm²**. With 0.35 mm sections the corresponding estimates are **1,341 mm²** and **2,005 mm²**. These cases include the chip-side interfaces to external fiber weight storage. They exclude fiber coils, driver ASICs, RF pads and packaging. [Trainable layout and area ledger](training-evaluation/README.md)

A full-array forward replay of the 0.75 mm type-II guides with passive native returns gave **338.8 fJ/MAC** and **16.1% / 25.0%** field RMS error after one / two stages. It assumes flat return phase and zero excess loss in the uncharacterized separate-loop selectors and couplers. Adding 0.05 dB/lap to each return raised read energy to **716.2 fJ/MAC**. The 5.85 fJ/MAC result above uses the projected scalar guide. The SOA comparison also evaluates a lower-loss reference and the electrical cost of populating the SOA sites. [Passive-return results and assumptions](training-evaluation/passive-returns/README.md)

The separate-return type-II design has single-cell simulations of retrieval and weight updates. The earlier 0.75 mm intermodal full-array replay used a different coupon and exceeded the solver's permitted pump peak. [Material replay](../../../archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/material/loaded-L2.json) · [Single-cell evidence and assumptions](training-evaluation/README.md)
