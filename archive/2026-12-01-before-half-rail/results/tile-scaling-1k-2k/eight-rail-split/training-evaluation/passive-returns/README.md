# Can the 1540 nm return loops run passively?

The later [forward-energy search](../forward-energy/README.md) prices physical SOA bias and noise, compares signal-only and partial-result gain, and retunes the passive circuit. The 13.64 fJ/MAC case below gives the value of reducing loss ideally at the original switch and row settings.

Each 128 × 128 cell has two DFG guides. Each guide returns the input and the running partial result on separate paths. There are four possible semiconductor optical amplifier (SOA) sites per cell and 256 across the eight-rail array. The read tests below use eight pumped row-output amplifiers. During an SFG weight write both native returns are isolated. The 770 nm fiber bank has its own gain and refill. [Cell schematic](../../../../../design/eight-rail-training/cell-128.svg) · [Write schematic](../../../../../design/eight-rail-training/cell-update.svg)

## Why 66 visits can work with passive returns

In the weak-conversion limit, the contribution generated on visit $m$, numbered from 0 to 65, has already traversed the signal return $m$ times. It subsequently traverses the partial-result return $65-m$ times. For flat, fixed per-lap power losses $L_x$ and $L_y$ in dB, its field multiplier up to common injection and release factors is

$$
a_m=10^{-[mL_x+(65-m)L_y]/20}.
$$

With equal losses every Fourier term receives the same attenuation. The DFG pump program and row amplifier can restore that common scale within their power and noise budgets. The archived RF return contributes 0.2565 dB/lap, and the 0.75 mm guide at the assumed 0.5 dB/cm adds 0.0375 dB per traversal. At 0.294 dB/lap the 65 intervals cost **19.11 dB**, leaving **11.1% of the field amplitude** (1.23% of the power) relative to lossless propagation. This calculation isolates passive loss. The numerical replay also includes the conversion visit, final extraction, and loaded three-wave dynamics. [Fourier compiler](../../../../../archive/2026-11-29-mvm-design-search/results/spatial-awgr-4h/fabric/stationary.py) · [RF and optical return settings](../../../../../archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/README.md) · [Guide loss model](../../../../../archive/2026-11-29-mvm-design-search/results/spatial-awgr-4h/material/bus_loaded.py)

Loss **imbalance** changes the matrix if the original weights are left in place. An extra 0.05 dB/lap in just one path creates a 3.25 dB spread between the earliest and latest Fourier terms. Known flat losses can be included when compiling the 66 pump packets. A single output gain adjustment cannot independently restore those terms. Training would also need the native optical weight updates to follow the same visit-dependent calibration. The partial-result path in the drawing includes an extra error/return selector. The insertion loss, phase and spectral variation of both complete returns remain unmeasured. As a component comparison, Chen et al. measured 0.2 dB and 0.6 dB for two polarizations through one thin-film lithium-niobate rotator-splitter at 1550 nm. That is a different device. [Component measurement](https://doi.org/10.1364/OL.562082)

## Full 1024 × 1024 forward read

The comparison uses 0.75 mm type-II guides, eight rails, independently programmed dense matrices, a 43 dB nominal row OPA, 12 input vectors and two optically cascaded stages. The solver recompiles the weights for each stated loss, uses the same matrices, device seeds and inputs in each case, and passes the actual first-stage optical output into the second stage. Field error is relative RMS over the full optical record. The energy model assumes 96 independent vectors per resident matrix and includes the matrix-pump cold fill and top-ups, shared row restoration, and RF switching. The figures below apply to forward reads with prepared optical inputs and weights. They exclude physical SFG write energy, weight synthesis, and external control power. [Held-out settings](../../../../../archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/rf9-selected-heldout-L2.json) · [Full-array solver](../../../../../archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/wide/wave.py)

| Native returns at 1540 nm | Common loss per interval, including guide | One-stage field error | Two-stage field error | Read energy per MAC, stage 1 / stage 2 | Minimum local gain, stage 1 / stage 2 |
|---|---:|---:|---:|---:|---:|
| Passive, zero excess loss assigned to the separate selectors and couplers | 0.294 dB | 16.1% | 25.0% | 338.8 / 338.7 fJ | +0.51 / +0.40 dB |
| Passive, 0.05 dB extra per lap in each return | 0.344 dB | 34.0% | 58.3% | 716.2 / 716.0 fJ | +1.37 / +1.01 dB |
| Ideal reduction of 0.25 dB per lap in each return | 0.044 dB | 16.5% | 22.3% | 13.64 / 13.64 fJ | +0.01 / −0.09 dB |

At the passive baseline, **333.6 of 338.8 fJ/MAC** in stage one goes to the weight pumps. The modeled output gain is sufficient to cascade the two stages. Matrix fidelity and the pump power needed to produce the native output are the limiting quantities. A 0.05 dB increase on each return adds 3.25 dB across the inter-visit path. Maintaining the same signal scale then needs about 2.11× the pump energy in the weak-conversion limit. The loaded simulation also shows the accompanying increase in distortion.

The third row models a lower passive loss directly. It gives an optimistic estimate of what ideal loss compensation could save. A physical SOA implementation needs its electrical bias, added noise, coupling loss and saturation included. At one vector per 6.7 ns and 1,048,576 useful MACs per vector, each 1 mW of continuous electrical bias per populated site adds **1.64 fJ/MAC** if all 256 sites are populated. The 13.64 fJ/MAC row excludes this cost. The archived **5.85 fJ/MAC** result used a separate, much stronger projected scalar-conversion model. All three rows here use the shorter 0.75 mm type-II coupon and the same nominal output OPA setting. They establish a comparison at those settings. Measured return losses, full-band phase, and a noise and power comparison of actual gain devices would decide which sites to populate.

## What the separate paths can tolerate

A companion check isolates one 128 × 128 cell. It uses the archived standalone fixture, four row-normalized dense matrices, four input probes per matrix, and clean output from the 43 dB OPA. The energy ratios below compare the **cold optical matrix-pump load** with that same cell at zero excess loss. The rows with additional loss recompile the weights at the specified losses. [Standalone material fixture and seeds](../../../../../archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/type_ii_read.py)

| Extra signal loss (dB/lap) | Extra partial-result loss (dB/lap) | Cold pump energy relative to baseline | Decoded output error across matrices |
|---:|---:|---:|---:|
| 0 | 0 | 1.00× | 14.3–17.8% |
| 0.10 | 0 | 2.20× | 10.7–13.7% |
| 0 | 0.10 | 2.26× | 11.7–15.1% |
| 0.10 | 0.10 | 4.22× | 10.1–12.1% |
| 0.20 | 0.20 | 18.55× | 42.3–47.9% |

The moderate-loss points move the recompiled single cell to a different nonlinear operating point. Their lower decoded errors come with higher pump energies. The single-cell metric and its standalone input power also differ from the full optical-field cascade above. For a hardware decision, measure round-trip loss and phase versus tooth on **each** 1540 nm return, then measure the emitted field, gain, noise and pump consumption after 66 visits. If gain is needed in a particular return, the SOA also needs a bias, saturation and amplified-spontaneous-emission budget at the circulating comb power.

## Reproducing the full-array comparison

Run the following from the [archived training-evaluation directory](../../../../../archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/README.md) with NumPy and SciPy. The material constructor uses the coupon strength normalized to 25 GHz and the bank applies its 24/25 grid factor once. At 24 GHz the resulting strength is 0.000189 per pJ. The single-cell comparison above uses the archived standalone fixture as written, retaining its extra 24/25 factor. Relative cold-load ratios in that table use the same fixture throughout.

```python
import json
from types import SimpleNamespace
from unittest.mock import patch
import type_ii_read as tile

settings = json.loads((tile.HERE.parent / "rf9-selected-heldout-L2.json").read_text())["options"]
coupon = tile.Coupon(length_mm=0.75, segments=1, native_db_cm=0.5, high_db_cm=1.0, eta=5.6)

for extra_db in (0.0, 0.05, -0.25):
    class Material(tile.MaterialBanks):
        def __init__(self, config, weights, seed):
            config = config.copy()
            for key in ("lap_db", "idler_db", "last_signal_return_db", "last_idler_return_db"):
                config[key] += extra_db
            super().__init__(config, weights, seed, coupon=coupon)
            assert abs(self.slope - 0.000189) < 1e-12

    class Array(tile.wave.RestoredBank, Material):
        pass

    with patch.object(tile.wave, "RestoredBank", Array):
        result = tile.wave.run(SimpleNamespace(**settings))
    print(extra_db, result["stages"])
```

To reproduce an asymmetric cell row, obtain `(config, device, opa), options = tile.selected_fixture()`. Copy `config` and add the signal excess to `lap_db` and `last_signal_return_db`, and the partial-result excess to `idler_db` and `last_idler_return_db`. Patch `tile.selected_fixture` to return this modified tuple and run the 0.75 mm cases in `tile.run()`. Compare `decoded_dense_read_nrmse` and the mean `cold_matrix_waveguide_pump_pj_pre_trim` across its four seeds.
