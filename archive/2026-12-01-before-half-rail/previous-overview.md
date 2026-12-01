# Optical matrix–vector multipliers

## Direct complex multiplier at 512 × 512 and 1024 × 1024

The multiplier can also emit **the elementwise conjugate of $Ax$**. The weighted DFG guides generate each row on its final tooth. With one shared phase-preserving output amplifier, the 512 and 1024 versions used **6.11 and 5.61 fJ per complex MAC** in simulation at 96 reads per matrix, with **25.8% and 24.3%** one-stage field error. Using the same amplifier settings, the ordinary $Ax$ circuit used **5.66 and 4.85 fJ**, respectively. A 1024 conjugated-output version with two shared gain guides reached **8.78 fJ**, **20.1%** one-stage field error and **−0.058 dB** weakest local gain. All conjugated-output figures assume high polarization isolation. [Conjugated-output schematic](results/complex-dot-3h/conjugate-output/native-output.svg) · [Matched energy and accuracy comparison](results/complex-dot-3h/conjugate-output/README.md)

One occupied comb tooth carries one complex coordinate as amplitude and phase. Each matrix row produces one complex output tooth on the same frequency grid. On the 128-tooth port, four input rails make a 512-coordinate vector and eight make a 1024-coordinate vector. [1024 × 1024 optical schematic](results/complex-dot-3h/architecture-1024.svg) · [512 × 512 optical schematic](results/complex-dot-3h/architecture-512.svg) · [Inside one guide and its weight loop](results/complex-dot-3h/guide-ports.svg) · [Architecture and optimization results](results/complex-dot-3h/README.md)

Using one shared output converter and two following gain guides, the simulated 512 and 1024 multipliers used **7.22 and 6.83 fJ per complex MAC** at 96 reads per programmed matrix. On new dense complex matrices, the respective one-stage optical-field errors were **19.5% and 19.3%**. Both were about **29% after two matrices**. These figures assume the low-loss material case and count on-chip supplied pump energy and electrical switching. The comparison also includes circuits with passive input distribution, a single output guide and fewer rows per step. [Energy, parts, footprint and precision](results/complex-dot-3h/qualification.md) · [Device assumptions](results/complex-dot-3h/method.md)

At 1024, two parallel input amplifiers per rail and one shared 39 dB output guide reached **6.45 fJ per complex MAC** on an eight-vector test, with 17.7% / 24.7% field error after one / two matrices. The model assigns this version 1,041 nonlinear guides and 338 mm² of occupied optical sites. [1024 lower-energy replay](results/complex-dot-3h/validation/045-split-input-gain-1024.json)

## Signed-real 1024 × 1024 eight-rail multiplier

The multiplier applies an arbitrary dense signed-real matrix to a vector carried on eight frequency combs. Each input rail carries 128 real coordinates on 132 teeth spaced by 24 GHz. Eight output combs use the same encoding, so a second multiplier can accept the result directly.

In the **dot-product design**, each input rail meets the weight comb for its own 128 matrix columns. Only the partial-result field passes between successive difference-frequency generation (DFG) guides. The spent input exits at each guide, and its residual pump returns to that guide’s weight loop. Each parallel path accumulates one encoded output tooth at a time. [Which inputs multiply which weights](archive/rows-per-step-2h/rail-weight-pairs.svg) · [Full 64-row-per-step multiplier](archive/eight-rail-dot-1h/layout/dot-product-map.svg)

![Two adjacent DFG guides. Input rail 1 and pump 1 enter and exit the first guide. The green partial result goes on to the second guide, where rail 2 and pump 2 enter.](archive/rows-per-step-2h/guide-handoff.svg)

At **64 effective rows per step**, 33 parallel paths reuse the input for 16 weight steps. At **32 rows per step**, 17 paths reuse it for 32 steps. Each path has eight matrix guides. The output amplifiers generate conjugate frequency partners for the signed-real matrix encoding. [Optical connection between two guides](archive/rows-per-step-2h/guide-handoff.svg) · [Input replay circuit](archive/rows-per-step-2h/input-replay.svg) · [Energy and area study](archive/rows-per-step-2h/README.md)

At a common 313 useful TOPS and 96 vectors per programmed matrix, **64 effective rows per step** gave **7.44 fJ per real MAC** with **280 nonlinear guides**. **32 rows per step** gave **9.16–9.17 fJ/MAC** with **152 guides**. Their densely packed optical sites occupy **118.6 and 94.2 mm²**, respectively. A wider **128-row** version reached **5.32 fJ/MAC** with **544 guides**. The estimates include amplifier pumps, weight replenishment and switching. Measured in simulation on dense signed-real matrices, one-stage optical-field RMS errors were **14.9%, 15.8–16.2% and 14.7%**, respectively. [Simulation results, guide inventories and packaging bounds](archive/rows-per-step-2h/README.md)

## Optical layout of the earlier trainable multiplier

One **128 × 128 cell** uses two nonlinear guides, one for the even input teeth and one for the odd teeth. **Each guide has three loops.** Two on-chip loops return the input and the accumulated partial result. The third is an off-chip fiber loop that stores 66 weight-pump packets. The purple paths show where the pump enters each guide and how the residual gets back to its own storage loop for a later vector. [Open the full component schematic](design/eight-rail-training/cell-128.svg)

![Both guides in one cell, each connected to a closed 770 nm weight-pump loop with a read tap, bypass, residual-return coupler, coherent refill and 66-slot fiber delay. The separate input and partial-result loops feed the shared row output.](design/eight-rail-training/cell-128.svg)

| Companion schematic | What to follow |
|---|---|
| [Eight-rail array](design/eight-rail-training/array.svg) | Trace an input column through the 64-cell matrix to the 16-field sum and amplifier shared by each output row. |
| [SFG weight write in one parity guide](design/eight-rail-training/cell-update.svg) | Trace the saved input and row error through one of the same guides to the port carrying the weight correction. |
| [Off-chip weight-pump loop](design/eight-rail-training/weight-memory.svg) | Follow a packet from the read tap through residual/bypass recombination, coherent refill, the weight-write coupler and the fiber delay back to the tap. |

Across 66 visits, each parity guide maps its 66 occupied input teeth to all 132 output teeth. A weight packet programs the Hankel coefficients for each visit. The whole array uses **128 matrix guides and eight output amplifiers** and performs **1,048,576 useful real MACs per vector**. [Architecture, Fourier decomposition and inference results](results/tile-scaling-1k-2k/eight-rail-split/README.md)

## Footprint and performance

For the selected 1024 × 1024 array, the primary forward-read estimate counts prepared optical pump energy at the chip and RF-driver electricity. With 1.0 mm DFG guides and 3.0 mm switches, the same dense test gives **35.88, 38.15 and 43.13 fJ per real MAC** for assumed pump round-trip losses of **1.08, 1.70 and 3.30 dB**. Throughput is **313 useful TOPS** and the one-stage optical-field RMS error is about **15%**. A separate 96-vector burst with 4.5 mm switches used **32.04 fJ/MAC** at 3.30 dB with **15.63%** one-stage error. These are modeled processor energies. The table below preserves earlier studies under their original assumptions. [Matched energy, accuracy and historical wall-plug comparisons](results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/energy-optimization/README.md)

| Estimate or simulation | Operating point | Result |
|---|---|---|
| Packed trainable array | 0.75 mm type-II guides, separate signal and partial-result returns, external fiber weight memory | **1,352 mm²** of optical sites. Separate delay spirals and 80% fill give **2,018 mm²**. |
| Packed guide-length comparison | Same array with 0.35 mm guides | **1,341 mm²** packed, **2,005 mm²** with separate spirals and 80% fill. |
| Type-II forward read with retuned switches and row pumps | 0.75 mm DFG guides, paired 3 mm switches, passive signal and partial-result returns, 45 dB nominal row gain | **About 82–85 fJ per real MAC** on random row-normalized matrices at **313 TOPS**, before external source and control overhead. [Energy, optical gain and precision](results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/forward-energy/README.md) |
| Held-out scalar inference simulation | Common-return design, projected conversion efficiency, 96 vectors per weight load | **5.85 fJ/MAC**, **313 useful TOPS**, **10.28%** single-stage and **14.12%** two-stage optical-field RMS error. |

The area estimates omit the package, RF pads and external fiber storage. With the drawn **0.75 mm type-II guides**, original 9 mm switches and 43 dB row gain, passive native returns and zero excess loss assigned to the additional couplers and selectors, the forward simulation gave **338.8 fJ/MAC** and **16.1% / 25.0%** full-field error over one / two stages. The matrix weight pumps dominated the cost. The **5.85 fJ/MAC** figure uses the stronger scalar-conversion assumption. Physical loss in the separate returns and energy for an SFG weight write remain open. [Return-loss and SOA study](results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/passive-returns/README.md)

The reference cross-section used the least forward energy near **0.70 mm** in the guide-length sweep, at **80.3 fJ/MAC**. A **1.50 mm** guide with half the group-velocity mismatch gave **47.1–47.2 fJ/MAC** in simulation, conditional on achieving that dispersion at the same normalized nonlinear efficiency and propagation loss. With eight additional shared input amplifiers and retuned drives, the **0.75 mm reference** gave **36.8 fJ/MAC**. The **1.50 mm reduced-mismatch design** gave **26.5 fJ/MAC**, with **15.0% / 22.9%** one-stage / two-stage field error on its held-out case. [Electrical energy breakdown and architecture comparisons](results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/energy-drivers/README.md)

The evaluation includes the full-array pump-limit test and distinguishes single-cell recall measurements in simulation from the full-array projections. [Area ledger and accuracy studies](results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/README.md)

For fabrication context, a silicon photonic switch has been demonstrated on a single **40 × 40 mm** stitched die, and a silicon photonics platform has demonstrated **50 × 50 mm** interposers. These devices establish precedents for footprint. The proposed multiplier still requires validation of phase matching and yield across its nonlinear guides. [40 mm switch die](https://opg.optica.org/abstract.cfm?uri=ofc-2019-Th1E.5) · [50 mm interposer](https://doi.org/10.1016/j.mee.2015.10.019)

The numerical models, raw results, earlier designs and superseded drawings are available in the [research archive](archive/README.md).
