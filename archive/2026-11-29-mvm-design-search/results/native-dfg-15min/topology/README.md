# Two spatial DFG interactions feeding one native idler

A 64 × 64 dense signed-real MVM can fit into 16 visits to each of two physical guides if **each guide implements two independent nonlinear mode overlaps**. Split a doubled 40 ps input packet four ways. Fixed relative input delays of 0, 10, 20 and 30 ps start four Fourier-order sequences. A 0.625 ps differential delay per visit increments their Fourier order. In each guide, data modes 0 and 1 meet weight modes 0 and 1; both matched pairs emit into the same collected idler. The two guide outputs are summed, filtered, converted into the input polarization or spatial mode by a passive mode router and amplified. The weight source supplies 127 distinct frequencies at 25 GHz spacing per mode. Two independent complex amplitudes are required per guide per frequency, giving **254 spatial-frequency weight channels per guide**. Four resident pump rails carry the programmed mask trains.

For teeth indexed by j and k, the pump at 2f₀+(j+k)Δ drives the idler at f₀+kΔ. The Fourier coefficients on antidiagonal j+k supply arbitrary matrix entries. The physical map is Wx* on complex optical fields. Ordinary real amplitudes therefore give Wx in the original encoding. Basis tests and independent vectors are recorded in [initial.json](initial.json). The scalar 32-order shortcut leaves approximately 50% relative RMS error for random dense matrices. A reciprocal alternative uses four independent directional input and output rails in two counterpropagating guides. Its normalized pump requirement is twice the shared-idler design at equal slope and depth in the weak calculation.

## Loaded screen

The four `port-*-m20.55.json` records use the same fixed settings. Each holds 96 independently drawn signed columns at a time-fixed dense matrix on three independent pump-memory streams. Two stages have different row-normalized matrices. The output amplifier is the archive’s 30 pJ saturation energy, 30 dB gain limit, 3.01 dB noise figure, 0.35 recovery model. The program assumes an effective native coupling of 0.032/pJ on both spatial-mode pairs, corresponding to 4× the archived reference. A fixed 0.18/0.55 dB margin was applied above each separately calibrated amplifier bias. The first three seeds informed these margins. Seed 24011 tested the frozen settings.

| Seed | Stage 1 / stage 2, warm fJ/MAC | Two-stage field RMS | Minimum gain stage 1 / stage 2 |
|---|---|---|---|
| 101 | 4.98 / 5.27 | 14.50% | +0.103 / +0.351 dB |
| 2017 | 4.99 / 5.43 | 13.90% | +0.092 / +0.163 dB |
| 8861 | 5.02 / 5.54 | 13.79% | +0.022 / +0.001 dB |
| 24011 | 5.02 / 5.47 | 14.41% | +0.028 / +0.225 dB |

Charging a full weight fill for every vector gives 12.11–12.75 fJ/MAC across these eight stages with the same amplifier rail. The archive's repeated-weight SFG/DFG comparator was 8.79–8.84 fJ/MAC total core at 96 calls. The model excludes electronic scheduling, stabilization, source and packaging. Three coupled-wave effects enter the compute model: pump depletion, coherent pump return across independent vectors, and stimulated parametric gain of the seed and idler. A six-field test also admits a parasitic odd idler. The conserved differences and passive projection are checked in [audits.json](audits.json). The ordinary two-pair case includes 45 dB power isolation at the output selector for each equal-phase leaking data mode. A 192-vector vacuum trace for the first stage estimates compressed-band spontaneous DFG emission near 21 photons/tooth after nominal amplification. Noise injection treats that estimated variance as white and independent at both stages; it does not propagate the full quantum covariance through depletion.

Seed 101 gives 10.30–10.35 fJ/MAC with 1× the archive coupling and 6.73–6.75 with 2×, at the separately tested 0.16 dB gain margins. Across 16 visits, charging an additional 0.15, 0.30 or 0.45 dB of unmeasured multimode routing loss per hop moves the frozen seed-101 pair to 6.06/6.33, 7.66/7.92 and 9.86/10.11 fJ/MAC respectively. Raising the separate pump return from 0.30 to 1.08 dB while holding data/idler losses fixed yields 5.72/6.00 for seed 101 and 5.77/6.22 for blind seed 24011.

## Hardware conditions

A common output avoids the 3 dB lane-combiner normalization of independent directional outputs. Two parity-matched triplets must simultaneously have usable nonlinear overlap and low group-velocity mismatch. Mode routing, polarization recovery and temporal cropping must preserve phase through 16 visits. At a 5 mm interaction length a half-power phase-matching window gives |Δk| ≤ 557 m⁻¹ per active triplet. With both centers perfectly matched, the sum of pump–data and pump–idler group-index differences in magnitude must stay below about 0.034 for a whole 64 × 64 tooth grid at first order. Complex phase ripple and pointwise efficiency require measurement across both grids. Higher-order mode efficiency in lithium niobate is geometry dependent. [Experimental layer-poled waveguide study](https://www.nature.com/articles/s41377-024-01645-5) and [group-index-matched frequency conversion](https://www.frontiersin.org/journals/photonics/articles/10.3389/fphot.2022.951949/full).

Counterpropagating type-II downconversion in one PPLN guide near 770.2/1540.4 nm has experimental precedent. That single-frequency spontaneous pair source supports the reciprocal alternative’s direction and polarization choice. A seeded 127-line transfer tensor and independently controllable multimode weights still require device measurements. [Degenerate type-II Sagnac PPLN experiment](https://cpb.iphy.ac.cn/en/article/doi/10.1088/1674-1056/acd8b3).

A separate-rail floorplan reserves four data loops, two idler loops, four pump returns, the duplicate-packet line, three static delay offsets and eight two-color modal interface sites. The nominal estimate is 71.11 mm², versus 70.32 mm² for the archived Fourier system. Compact and loose layout assumptions give 25.05 and 157.20 mm². Modal interfaces are priced as filter-sized placeholders. [Layout and bandwidth ledger](layout.json).

All reported efficiencies refer to the stated dense workload at 180,000 photons per unit-amplitude tooth. An aligned all-ones input to a full-rank row-normalized nearly-common-row matrix requires 95.10 pJ optical output at the same encoding brightness. A 26 dB output restoration and 12.1% added-light efficiency would cost 191 fJ/MAC for that vector in the output amplifier alone. Positive gain on sampled dense vectors does not establish arbitrary-depth signal-to-noise or a worst-case energy guarantee.

## Reproduce the frozen runs

From this directory, compile the six-mode RK4 cell, then run the NumPy/SciPy driver with the project’s Python.

```sh
cc -O3 -fPIC -shared -std=c99 multimode.c -o /tmp/native_dfg_15min_multimode_v2.so
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
for seed in 101 2017 8861 24011; do
    python port_and_vacuum.py --seed "$seed" --quantum --gain 26 --calls 96 --er 45 --margin .18 --margin2 .55
done
python audits.py
python layout.py
```

With both 1.08 dB pump return loss and 0.20 dB extra modal routing loss per data/idler hop, the final loaded tests give the following. Seed 24011 gives 7.94/8.38 fJ/MAC, 13.51% RMS, and 0.056/0.297 dB worst projected gain. Seed 101 gives 7.90/8.15 fJ/MAC, 13.58% RMS, and 0.117/0.407 dB worst projected gain.
