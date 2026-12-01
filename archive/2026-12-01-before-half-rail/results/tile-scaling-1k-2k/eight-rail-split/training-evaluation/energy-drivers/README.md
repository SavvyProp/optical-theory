# Why the eight-rail forward energy rose, and how much can be recovered

## Where the extra energy came from

The earlier 5.85 fJ/MAC projection and the 81.65 fJ/MAC estimate use the same 1,048,576 useful real MACs per vector, 313 TOPS, and 96 vectors per resident matrix. They assume different matrix guides, switch drives and optical gain settings. Averaging the two independently programmed stages gives the following electrical energy per useful real MAC. [Original scalar run](../../../../../archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/rf9-selected-heldout-L2.json) · [Retuned type-II run](../../../../../archive/eight-rail-forward-energy/results/resident-v_r3_g45_b360000_t0.36_s1243919_n10_dense_u0.84_l5_x0.json)

| Electrical energy in fJ/MAC | Scalar projection | Retuned 0.75 mm type-II | Increase |
|---|---:|---:|---:|
| Matrix weight pumps incl. refill | 0.63 | 63.67 | +63.03 (83.2%) |
| RF switch drivers | 3.38 | 14.69 | +11.31 (14.9%) |
| Row-amplifier pumps | 1.83 | 3.29 | +1.45 (1.9%) |
| **Total** | **5.85** | **81.65** | **+75.79** |

The old scalar coefficient was a projected fourfold improvement over a prior scalar reference. At 24 GHz the matrix solver used 0.03072/pJ. The short type-II guide at the assumed 5.6 W⁻¹ cm⁻² gives 0.000189/pJ, **163 times weaker on center**. Weak-conversion field scales with the square root of pump energy times the square root of this coefficient. Achieving the same field therefore requires much more pump light. Path loss and phase mismatch make the penalties frequency dependent. [Origin of the fourfold projection](../../../../../archive/2026-11-29-mvm-design-search/results/spatial-awgr-4h/monarch/findings.md) · [Material normalization](../../../../../archive/2026-11-29-mvm-design-search/results/spatial-awgr-4h/material/aperture.py)

To isolate these effects, we replayed the same two input vectors and same matrices at the original 9 mm switch and 43 dB row settings. Electrical RF plus row pumping held constant at 5.22 fJ/MAC throughout. Each row below changes the preceding model. The attribution to each step depends on this order. [Matched runs and full two-stage ledger](../../../../../archive/eight-rail-energy-followup/attribution/attribution.csv)

| Cumulative change in simulation | First-stage fJ/MAC |
|---|---:|
| Original scalar model | 5.85 |
| Replace only its center conversion slope with the 0.75 mm value | 107.90 |
| Use distributed type-II propagation and actual group delays, with zero guide propagation loss | 185.27 |
| Include 0.5 dB/cm native propagation loss | 322.25 |
| Include 1 dB/cm propagation loss for the 770 nm weight pump | 338.81 |

The native guide alone dissipates only 0.0375 dB per pass. Over 66 visits that is roughly 2.5 dB, before switch and access losses. The weights must also compensate the weak pairs at the spectral edges. The retuning to 81.65 fJ/MAC shortened the lossy switches to 3 mm and shifted more amplification to the eight shared row outputs. The **13.64 fJ/MAC** estimate assumed an ideal 0.25 dB reduction on each return, about 16.25 dB over 65 inter-visit intervals, with zero bias draw and zero amplifier noise. [Ideal-compensation control](../passive-returns/README.md)

## Changing the matrix guide

A matched length sweep gave **138.1, 80.3, 81.7 and 132.9 fJ/MAC** at **0.35, 0.70, 0.75 and 0.96 mm**, respectively, with the reference type-II dispersion. Extending to 1.05 mm weakened the outermost required interaction by about 72× compared with 0.75 mm, even though center conversion almost doubled. A conditional **1.50 mm** design that halves both group-index mismatches while retaining nonlinear overlap and propagation loss gave **47.1–47.2 fJ/MAC** on two independent matrix pairs. Doubling the normalized efficiency at the original 0.75 mm instead gave **49.8 fJ/MAC**. The long-guide forward-read tests leave SFG write accuracy and physical realization of the redesigned guide open. [Full guide-length sweep and settings](../../../../../archive/eight-rail-energy-followup/lengths/README.md)

## Returning more of the weight pump

For the 81.65 fJ/MAC design, the calculated DFG residual retains about 98.3% of the incident pump energy before the external return and coupler. The measured-in-simulation field overlap with the desired packet exceeds 0.99999. Most of the steady refill replaces circuit loss. For 96 reads at 1.08 dB external loss the best static feedback amplitude is **0.842**, essentially the existing 0.84. More aggressive static feedback makes the cold fill expensive because the source then injects through a weaker coupler.

One alternative uses the existing or an additional tunable fiber coupler in direct-injection mode for the first vector, then switches to **0.875 amplitude feedback** for the remaining 95. At zero excess switching loss it used **74.8 fJ/MAC** on 12 probes with 15.7% / 21.8% field error and +0.06 / +0.01 dB minimum stage gain. With just **0.10 dB incremental insertion** it used **80.3 fJ/MAC**. At approximately 0.125 dB extra loss the saving is gone even before electrical control. The high-band couplers must also pass the 6.384 THz weight spectrum. Delivery loss on fresh light before the modeled source plane, if present, must be charged separately. [Coupler replay and holdout](../../../../../archive/eight-rail-energy-followup/weight-return/nom12.json) · [0.10 dB insertion case](../../../../../archive/eight-rail-energy-followup/weight-return/loss0p10.json)

## Reducing native-loop loss

At the original 3 mm switch settings, reducing the loss of **each** native return by 0.03 dB reduced energy from 81.7 to **59.0 fJ/MAC**. The six-probe matched comparison gave 16.6% / 23.5% field error for the baseline and 16.7% / 23.5% after the change, with positive minimum local gains. A 0.06 dB reduction gave **44.6 fJ/MAC**, with 17.3% / 24.2% error. RF and row pumps used the same 17.98 fJ/MAC in all three cases. A small loss repeats roughly 65 times; a 0.03 dB improvement over 65 intervals saves about 1.95 dB of matrix-pump power. These runs specify a fabrication target for the complete broadband return. The extra insertion of the training selectors is still unmeasured. [0.03 dB change](../../../../../archive/eight-rail-energy-followup/switches/base12.json) · [0.06 dB change](../../../../../archive/eight-rail-energy-followup/switches/base09.json)

Merely lowering the switch drive voltage can backfire. A measured electrode technology reported 12.5 V·mm and approximately 0.3 dB/cm propagation loss. Using the lower drive voltage while leaving propagation at 0.15 dB/cm gave a simulated 60.6 fJ/MAC. Charging 0.3 dB/cm instead raised it to 87.1. This comparison illustrates why the drive and optical loss need to be measured on the same device. [Electrode measurement](https://doi.org/10.1364/OE.588103) · [Component-matched replay](../../../../../archive/eight-rail-energy-followup/switches/v12loss03.json)

## Amplifying each input rail once

Eight phase-sensitive PPLN amplifiers can sit between the native input ports and the eight even/odd interleavers. Each amplified field then feeds all eight cells in its input column. The 128 type-II DFG guides, their 66 Fourier visits, their 267 weight addresses, the 24 GHz native grid, the fiber weight memories and the eight row outputs retain their roles. Each added amplifier needs a phase-locked pump and pump add/drop couplers. In these tests each has its own charged pump reservoir.

The signed-real code pairs tooth $j$ with the conjugate at $131-j$. On that subspace an ideal phase-sensitive amplifier with field gain $a$ multiplies positive and negative coordinates by the same real scalar. Programming the DFG guides for $W/a$ gives $(W/a)(a x)=Wx$ at the original output brightness. The 770 nm matrix-pump **field** is proportional to those coefficients in weak DFG, so its **energy** falls approximately as $1/a^2$. This moves gain to eight shared locations ahead of the lossy fan-out and native return loops. Pump depletion, spectral response and any compression of the bright input limit the saving.

Each replay propagates the actual paired optical field and data-dependent depleted pumps in both added and original amplifiers. A fixed pump trim applies to all matrix weights in a configuration. The first stage receives coherent-state input fluctuations, and the second accepts the actual noisy field from the first. The simulator also retains the archived independent vacuum source at each post-fanout branch. This can count some incident signal vacuum twice; terminal filtering and shutter loss also lack a full complementary-port vacuum model. Reported field errors are sensitivities under this convention. The comparison charges the additional input and existing output pumps at 25% wall efficiency with 2,048-read pump residence, plus weight fills and replenishment at 96 reads and terminated RF drive. Prepared comb generation, phase-lock electronics, static controls, cooling and weight writes are outside the total. [Propagation and electrical ledger](../../../../../archive/eight-rail-energy-followup/input_gain.py)

A telecom experiment demonstrated a PPLN preamplifier with 16.8 dB phase-sensitive gain over 12.5 THz. It used synchronized signal/idler pairs and active phase locking. This provides a physical precedent for broadband preamplification. The proposed sub-mm input device's gain, distortion and pump-handling ability on a bright 3.144 THz pulsed comb need their own measurement. [Chen et al., 2025](https://www.nature.com/articles/s44172-025-00462-x)

With the original 0.75 mm matrix guides, eight 0.85 mm input amplifiers at 9 dB, paired 4.5 mm switches and 43 dB row amplifiers, the six-vector replay gave **36.77 fJ/MAC** and **14.7% / 21.6%** one-stage / two-stage field error. Minimum local gains were **+0.061 / −0.018 dB**. In stage one the weight pumps used 21.12 fJ/MAC, RF drivers 6.75, input amplifiers 5.20 and row pumps 3.69. This operating point used 500,000 photons per encoded unit and a fixed +1.05 dB weight-mask trim. A lower-energy screen gave **24.08 fJ/MAC** at **18.9% / 26.8%** field error. The packed optical-site model prices the 36.77 fJ configuration at approximately 1,273 mm², including paired RF delay matching. [Six-vector replay](../../../../../archive/eight-rail-energy-followup/results/input-preamp-holdout.json) · [Lower-precision screen](../../../../../archive/eight-rail-energy-followup/results/input-preamp-lower-precision.json) · [Packed area](../../../../../archive/eight-rail-energy-followup/sites.json)

Combining those input amplifiers with the 1.50 mm reduced-mismatch guide yielded **25.36 fJ/MAC** at the original trim. With a fixed +1.53 dB trim to improve gain margin, three matrix pairs used **26.48–26.50 fJ/MAC**. On a held-out eight-vector case the one-stage and two-stage field errors were **15.0% and 22.9%** and minimum local gains were **+0.360 and −0.016 dB**. Each 0.85 mm input amplifier requires about **8.35 W pulsed peak pump power** in this model. [Joint optimization and per-seed results](../../../../../archive/eight-rail-energy-followup/lengths/README.md#combining-longer-guides-with-shared-input-amplification)

