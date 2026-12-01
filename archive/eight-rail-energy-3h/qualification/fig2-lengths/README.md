# Effect of the reference ridge's measured-geometry dispersion curves

The reference 1.275 µm ridge has almost flat native group-index curves near 1.542 µm. Two independent graph extractions of Kumar et al. Fig. 2c gave approximately +293, −13 and −25 ps²/km for pump, signal and partial result. The estimated graph-reading sensitivities are ±12, ±20 and ±20 ps²/km. These modal curves were calculated for the fabricated cross-section. The group-index matching and conversion-band contour were experimentally checked. This study uses the existing 0.5/0.5/1 dB/cm low-loss projection for signal, partial and pump. Those loss figures were not all measured on that device. [Primary source](https://doi.org/10.3389/fphot.2022.951949) · [Digitized slopes](../../materials/reference-gvd-fits.json) · [Material cards](../../materials/cards.json)

Both columns use the same pair of arbitrary row-normalized random matrices in cascade, 3 vectors, independent input/row amplifiers, six Gauss mixing planes, 500,000 photons per encoded unit, 3.3 dB pump return, 1.5 dB fresh pump ingress, 10% electrical-to-optical pump efficiency, and 96 reads per weight load. The optical compiler compensates the known device response. Energy is averaged across stages and the cumulative RMS error uses the unscaled optical output. These operating points demonstrate the material change at a fixed architecture and gain setting.

| Guide length | First-order fJ/MAC | With Fig. 2c quadratic dispersion fJ/MAC | With quadratic dispersion, one-stage / two-stage field RMS |
|---|---:|---:|---:|
| 0.45 mm | [285.70](nominal-l045.json) | [285.74](fig2-l045.json) | 15.76% / 23.26% |
| 0.65 mm | [225.53](nominal-l065.json) | [225.61](fig2-l065.json) | 15.47% / 22.89% |
| 0.75 mm | [228.24](../physical-gauss6.json) | [228.38](fig2-l075.json) | 15.37% / 22.77% |
| 0.85 mm | [257.10](nominal-l085.json) | [257.37](fig2-l085.json) | 15.32% / 22.70% |

For a 0.75 mm guide at a native-band edge, 66 traversals through this ridge accumulate about 0.031 rad in the signal and 0.060 rad in the partial-result mode from the plotted second derivative. The corresponding values in the 650 nm ridge with tabulated dispersion are 0.46 rad and 1.26 rad. Even a ±20 ps²/km plot-reading uncertainty corresponds to only ±0.048 rad in this native edge-phase comparison. Both estimates omit higher-order dispersion and use the archived flat passive return unless compensation is explicitly selected.

The change in the table comes from the frequency dispersion of the active guide. Measuring the passive loop dispersion of a fabricated PIC remains separate work. The 650 nm ridge has different propagation slopes and should be evaluated with its own tabulated coefficients.


The table includes the switch pulses on both native loops. The original per-run JSONs preserve their older RF boundary. The repriced table uses the full forward optical release aperture for the partial-result switch. For the 4.5 mm paired RF electrodes used throughout, that changes the charge by +5.71 fJ/MAC across all candidates. The RF change leaves the simulated output fields intact. [Reconciled stage ledger](comparison.csv) · [Repricing script](compare.py)

At 0.75 mm, compensating the reference guide's GDD delivers little energy benefit. The plain guide uses **228.38 fJ/MAC**. Adding **0.03 dB in each of the signal and partial-result return arms** used **324.86 fJ/MAC** with zero GDD compensation, **324.81** at 50% compensation, and **324.79** at full compensation. The final two field errors in the full-compensation case were 14.98% and 22.33%, compared with 14.97% and 22.33% for the equally lossy uncompensated control. Achieving compensation through passive route geometry with smaller incremental loss could change the cost. Directly retaining the measured-geometry slopes already gives the sampled 0.65 mm minimum. [Paid loss control](fig2-l075-loss003.json) · [Half dispersion compensation](fig2-l075-comp50.json) · [Full dispersion compensation](fig2-l075-comp100.json)
