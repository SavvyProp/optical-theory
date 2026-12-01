# Loaded direct DFG search

Each of four independent traveling type-II guides receives one 770 nm, 127-tooth weight packet and one native 1540 nm signal. Sixteen sequential visits per guide generate the four disjoint sets of Fourier components of a dense 64 × 64 signed-real transform. The native idlers combine coherently. Signal and idler occupy distinct optical modes at the same frequencies. The native teeth have 25 GHz pitch. Each unguarded packet is 40 ps. The highest and lowest weight teeth are 3.15 THz apart.

## Optical model

For output index k and input index j the DFG weight tone is q=k+j. An inverse DFT along each antidiagonal supplies the 64 successive Fourier-order pump masks. The optical action on a complex input is conjugate-linear. For two independent real matrices the signed-real target is W₂W₁x. Calibration fits both matrices independently. In the ideal undepleted compiler, both native envelopes propagate with the exact fixed-pump hyperbolic interaction; Anderson iterations include the finite optical guard, loss, leakage and stimulated feedback. The resulting pump masks are charged.

The field simulation uses photon-normalized amplitudes and fourth-order Runge–Kutta integration of dS/dz = PI*, dI/dz = PS*, dP/dz = −SI. Each lap retains out-of-grid fields of the traveling signals on the oversampled grid and moves the idler left by one native-bin time increment without wrapping at the packet edge. The original study demultiplexes 64 native bins at its output and numerically translates each branch by an integer sample delay modulo 40 ps. This requires physical realization. The sibling area and interface audits evaluate the finite register and collection. The timing and footprint are independent modeled estimates.

The input guard follows the archived energy-conserving tap with a 1.5 ps switch edge and 0.3 dB insertion. Data/idler propagation costs 0.4/0.5 dB per lap, two 0.03 dB gate crossings and route loss from the archived clearance calendar. Parameter lap_extra_db adds equal loss to both fields each internal lap. Two imperfect unitary polarization adapters per visit have a calibrated relative phase of 0.7 rad with stable branch offsets. facet_drift changes that phase on held-out runs. At the shared port the optional output insertion and coherent cross-polarization leakage are independent. Extra losses are sensitivities and require a measured route budget to select a row.

The resident high-pump loop preserves a broadband exiting waveform for each chronological slot and stream. It drives mean-return compensation learned on separate calibration vectors. The fixed coupler with amplitude u and power return r² charges initial source energy |P|²/(1−u²) and, subsequently, |P−urE[Pout]|²/(1−u²). The loaded returning field, including prior vector-dependent distortions, adds coherently to the injected waveform. The source wall efficiency is 25%. High-pump energy per squared field is 1/slope pJ. The 0.032 and 0.008 per pJ cases are assumed native high-pump normalized slopes. The return-loss model is based on a 770 nm routing proxy. Source programming, trim power, standby amplifier bias, output interface uses beyond the explicitly modeled insertions, and monitor/electronic control energy are outside the core prices.

The native output amplifier is the archive's finite-pulse saturating model with 30 pJ saturation energy, 30 dB maximum unsaturated gain, 0.35 recovery persistence, a 3.01 dB noise figure and per-matrix held-out gain calibration. It charges the incremental electrical cost to add photons. The reported gain statistic weak_native_gain_min_db is the minimum *loaded* coherent projection in the sampled cascade before that stage's additive amplifier noise. It includes incoming noise and the model's stimulated/spontaneous DFG fields. It does not bound arbitrary inputs. Independent signal reservoirs supply one normal-ordered conjugate input vacuum photon per resolved mode at launch and native signal attenuation. This reproduces the spontaneous idler covariance of the undepleted, pure conjugating Gaussian transformation. It is approximate with pump depletion and cross-mode leakage. The pump itself is classical. The optical seed is supplied at the specified photons per unit native tooth amplitude.

## Reading the results

- sweep files contain early grid and adaptive searches on branch count, drive, brightness, coupler, return loss and delivered pump slope. Most grid rows have a clean ideal shared port.
- confirm files test a 1 dB shared port, 40 dB isolation, 0.1 rad phase change on its coherent bleed and 0.01 rad independent pump-loop phase noise. The 24 and 96 call runs explicitly retain the return/amp state. The reset parameter sets the interval between cold weight fills. The archive-matched seeds are 101 and 36117. Seeds 9026 and 9283 supply two additional matrix pairs.
- routing files test attenuation and polarization leakage per visit. retimed.jsonl uses a 1088 ps issue period and 0.989 dB pump return loss for four branches. Native-unity gain is a measured statistic on held-out inputs.
- phase-matching.json gives the undepleted cost of compensating group-velocity mismatch for two independent dense matrix pairs at each point. Centered first-order phase matching gives H[k,j] = sinc(0.025 ((k+j−63) Δt_p − (k−31.5) Δt_i)) with NumPy's normalized sinc and delays in ps. The result is pump energy inflation in the ideal linear compiler, excluding other rails. A zero of H eliminates that first-order matrix element.
- loaded-walkoff and 24-use-walkoff integrate the high-pump delay along the guide with zero-padded spectral shifts, finite packets, depleted coupling and compensating retiming. Both native modes are co-moving. Six longitudinal substeps and 8 samples per tooth are used in the 24-use run. The loaded comb source is pre-emphasized by the inverse sinc. Finite edges, feedback and dilation of the corrected pump alter the realized price.

The joint register-walkoff files add the area study’s finite two-gate optical field splice and common output shutter before native-mode projection. joint-burst files change the resident weight fill interval on this same finite registration and traveling-wave model. The 1.5 ps optical gate edge, 40 dB extinction, phase compensation and stable timing remain device assumptions. The joint test has conditional in-slot sampling. It still requires a realizable native output filter and cross-packet suppression. summary.json includes loaded trials completed by the 15-minute deadline.

## Reproduction

From the repository root, compile the helper and use the numerical Python environment.

```sh
gcc -O3 -fPIC -shared results/native-dfg-15min/loaded/threewave.c -o /tmp/native-dfg-threewave.so
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
/home/cadmium/miniconda3/envs/decoherence/bin/python results/native-dfg-15min/loaded/study.py --B 4 --db 29 --br 180000 --calls 24 --up 8 --steps 4 --output_db 1 --isolation_db 40 --bleed_phase .1 --lap_extra_db .2 --facet_isolation_db 40 --facet_drift .05 --loss 1.08 --u .8 --return_jitter .01
```

The example issues every 1200 ps. retimed.py calls evaluate directly with the 1088 ps calendar. Grid drivers honor the session deadline stored in the parent campaign.json.
