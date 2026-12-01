# Single-parity real 1024 × 1024 Fourier MVM

The 132-tooth native port already encodes **128 real numbers per rail** in a Hermitian optical field. Teeth $j$ and $131-j$ are complex conjugates. Each even tooth therefore carries the information of its odd partner. The ordinary one-parity DFG precursor is complex. The existing high-gain, phase-sensitive row amplifier can form its Hermitian component at the output and emit the original eight-rail optical code.

Each of eight input 2×2 optical parity splitters retains its even port. This comb fans out to eight output rails. One retained DFG guide per input/output rail pair projects 66 complex active input teeth onto all 132 physical output teeth. It visits 66 Fourier phases and uses the ordinary 267 weight-pump addresses. An 8:1 star feeds each row amplifier. The array has **64 DFG guides, 64 external weight banks, 128 native returns and eight row amplifiers**. The eight input amplifiers remain in the energy model. The original 6.7 ns issue interval still gives **313.01 useful TOPS on one vector issue**. Reusing the same matrix on two simultaneously processed vectors is a separate proposal.

## Using both AWGR ports across the array

A second physical layout sends each input rail's even AWGR output to four output rails, and its odd AWGR output to the other four. Tile $(o,i)$ uses parity $(o+i)\bmod 2$. Every tile still sees 66 complex teeth and every row still uses one 8:1 star. Each of the 16 AWGR outputs now has a 1:4 fanout. This increases the field incident on a retained guide by $\sqrt 2$ compared with splitting one parity eight ways, conserving total launched signal power across the array. The 8:1 row star gives a second $\sqrt 2$ per guide compared with 16:1. Together these two effects supply the factor of two required by the Hermitian projection at the same incoming native brightness.

Both ideal dense matrices were compiled from physical Fourier/Hankel masks and tested on all 1,024 basis inputs with this tile assignment. The normalized cascade error was $3.81\times10^{-14}$. The pump directional derivative and input adjoint were checked for both parity choices. The forward simulation explicitly completes each 1:4 with three vacuum modes and drives 64 separate SFG/DFG-capable sites. [Balanced assignment basis and adjoints](balanced-basis.json)

## Why an arbitrary real matrix fits

Let $U$ be the fixed physical port map, including the edge guard, $x=Ua$, and $J$ reverse frequency order within each rail. For real $a$, $J\bar x=x$. For a desired real tile $W$, put $A=UWU^T$. Its entries satisfy $A=J\bar A J$. Set $E$ to the 66 even input indices. A single guide can program every entry of $A_{:,E}$ with the 66-point Fourier inverse on each pump antidiagonal.

The normalized ideal row operation is $\mathcal P(v)=(v+J\bar v)/2$. Therefore

$$
\mathcal P\!\left(2 A_{:,E}\bar x_E\right)
=A_{:,E}\bar x_E+A_{:,E^c}\bar x_{E^c}
=UW a.
$$

At the physical ports, the change from a 16:1 to an 8:1 terminal star gives a factor of $\sqrt2$ in field per retained guide. A further $\sqrt2$ is needed for the projected output to match the original level. It can come from extra row or input gain, stronger retained weights, or a combination. Increasing full-array gain also changes the two-parity reference's pump cost and noise.

The basis test materializes complex pump masks for **each of the 64 tiles**, propagates the complete 1024-vector basis, and compares two independently drawn dense matrices and their cascade. Relative optical errors were $1.78\times10^{-14}$ on each matrix and $3.80\times10^{-14}$ in cascade. Exterior amplitude was below $7.8\times10^{-15}$. At ideal unsaturated 46 dB power gain, the finite PSA leaves about $2.47\times10^{-5}$ normalized error in the unwanted quadrature. These checks use the algebraic dispersion-free model. [Basis implementation](basis.py) · [Numerical proof](basis.json)

## Full-field hardware screening

The calibrated compiler solves each pump antidiagonal $p$ and the conjugate of $262-p$ together. The physical phase-matching response, high-band quadratic phase, two native returns, imperfect parity extraction and each row's coherent star enter the map. The central antidiagonal has one complex unknown per visit and is solved as a real system. Finite-gate iterations minimize the optical waveform error after the row quadrature projection. The complete noisy replay then propagates the unprojected precursor through the actual depleting row PSA and supplies its entire optical output to an independent matrix. Unused odd-port fields terminate at the parity splitter. The simulator retains dummy zero-interaction array indices to preserve the archived even-port vacuum normalization. Their pump and terminal contributions are zero. [Material-calibrated real-linear compiler](calibration.py) · [Physical solver and 64-guide RF ledger](physical.py)

| 0.75 mm reference ridge, 500,000 photons per native unit | fJ/MAC | One-stage / two-stage field RMS | Weakest local gain, stage 1 / 2 |
|---|---:|---:|---:|
| [128 guides, 43 dB row, six Gauss points](../../qualification/physical-gauss6.json) | 228.24 | 15.37% / 22.77% | +0.306 / −0.060 dB |
| [64 guides, 46.01 dB row, retaining the uncoupled even masks](reference-plus3.json) | 139.24 | 27.88% / 41.28% | +0.272 / −0.142 dB |
| [64 guides, 46.01 dB row, image-aware calibration](reference-projected.json) | 142.69 | 20.03% / 29.17% | +0.306 / −0.064 dB |

The two 64-guide rows use three Gauss nodes and the same test vectors and matrices. For the calibrated case, the two-stage mean electrical split is about **88.95 fJ/MAC for matrix weights, 21.43 for the row pumps, 25.93 for input pumps and 6.38 for RF switches**. Around 70% of the pre-amplifier field norm is in the unwanted quadrature. The actual row PSA suppresses it to roughly 1–2% at the native output on these traces. Remaining field error includes noise and finite-waveform distortion.

The baseline packed-site estimate for this 4.5 mm RF setting is **695.42 mm²** or **0.450 useful TOPS/mm²**, compared with 1,272.49 mm² and 0.246 for the 128-guide array. Independent native spools give 827.06 mm² occupied or 1,033.83 mm² at 80% packing. Both trainable selectors per surviving matrix guide remain in this area allowance. This is a priced site inventory. [Packed area, routing and counts](reference-area.json)

## Routed 1.00 mm narrow-ridge array

The balanced array uses a 1.0 mm matrix guide, 500,000 photons per native unit, a 3.3 dB external 770 nm return, 1.5 dB fresh delivery and a 10% source. Each 3 mm RF driver controls two electrodes. The input and row amplifiers have their own charged pump banks. The following initial screens use three independent vectors, two distinct dense matrices and three Gauss mixing nodes. Stages are cascaded optically.

| Layout and nominal amplifier gains | Mean fJ/MAC | One / two stages | Weakest gain |
|---|---:|---:|---:|
| [Single retained even parity, 9.5 / 43 dB](routed-equal.json) | 242.42 | 18.26% / 27.06% | +0.175 dB |
| [Balanced parity, identical 9.5 / 43 dB hardware and incoming light](balanced-A-screen.json) | 151.43 | 16.52% / 24.50% | −0.006 dB |
| [Balanced parity, 12.5 / 44 dB, individually retuned matrix drive](balanced-B-screen.json) | 107.06 | 19.18% / 29.16% | −0.328 dB |
| [Balanced parity, 11 / 44.5 dB and retuned matrix drive](balanced-C-screen.json) | 114.23 | 18.58% / 27.51% | −0.128 dB |

At the 151.43 fJ screen the parts average **92.61 fJ/MAC for the weight light, 26.05 for input amplification, 18.83 for row amplification and 13.95 for the native RF**. The corresponding all-even array spent 183.60 on weights at identical gain. Two six-node holdouts using six fresh vectors apiece gave **151.46 and 151.37 fJ/MAC**, with 16.65% / 24.97% and 16.63% / 24.63% RMS. Their respective worst on-stage gains were −0.035 and −0.098 dB. The focused Householder stress reached 39.34% / 70.96% RMS, 200.86 fJ/MAC and −2.49 dB. Its peak DFG drive reached 30.06 W compared with 1.25 W on the first dense holdout. Arbitrary-matrix algebra and average precision on random vectors are distinct claims. [Heldout 1](balanced-A-held1.json) · [Heldout 2](balanced-A-held2.json) · [Focused stress](balanced-A-focus.json)

On the first dense holdout a new matrix for every vector with the installed coupler and warm amplifiers would cost 383.73 fJ/MAC. A 25% pump source on the same prepared-port boundary gives 68.95 fJ/MAC at 96 matrix reads. Granting unit wall-to-optical and RF efficiency and zero fresh ingress loss gives 18.80 fJ/MAC at the unchanged physical return loss. These are electrical price sensitivities on the saved waveforms. [Shared price and workload boundaries](../../accounting.md)

The packed balanced layout occupies **592.51 mm²**, giving **0.5283 TOPS/mm² and 1,770 real matrix coefficients/mm²**. Separating every spool and assuming 80% packing gives 905.58 mm². The 16 passive 1:4 input fanouts need only 1.20 mm² more if each has its own access corridor. The 3 mm hardware uses 64 matrix waveguides, 64 error/return selectors, 128 native loops and 240 edge lands, and its 8 row and 8 input OPAs are included. These figures reserve the specified routing for the projected real update, whose optical fidelity remains untested. [Area record derived from the balanced optical configuration](balanced-area.json) · [Inventory](area.md)

At fixed 3 dB row boost, discarding all odd outputs produced 153.27 fJ/MAC with 19.82% / 28.40% on the 1 mm geometry. The stronger 4-way fanout improves precision at comparable electrical energy. Reusing the same matrix on two independent optical arrays is a different throughput and weight-residence case. [Unbalanced routed control](routed-plus3.json)

At fixed geometry, the bounded calibration with the row gain reduced by 1.25 dB gives **180.64 fJ/MAC**, 16.001% / 24.02% and +0.036 dB minimum local gain on the original three-probe screen. Tuning the finite-window fit more aggressively at 43 dB raises physical error even when its weak calibration residual improves. [Lower-gain screen](qualified-quiet.json) · [Finite-window stress](qualified-strong-fit.json)

A sweep of actual 267-tooth masks for one routed tile found the narrow ridge's minimum pre-trim single-tile pump launch at about **1.05 mm**. The 0.75, 1.00, 1.05, 1.20 and 1.30 mm points require 214.1, 173.9, 172.9, 187.1 and 224.1 optical pJ respectively for that tile. The 1.00 mm selected device costs only 0.56% more than the sampled single-tile minimum. The reference ridge at 0.65 mm requires 518.0 pJ, and from 1.10 mm its active transfer approaches a zero. This diagnostic holds the input and row amplifier settings and RF geometry fixed and rebuilds length-dependent native losses. Final fJ/MAC figures come from the two-stage physical replay. [Calibrated length screen](length-probe.json)

### Passive dispersion and inverse conditioning

Exact cancellation on every physical exterior frequency can give a very large drive for antidiagonals with only a few native outputs. The optional calibrated solver weights exterior amplitudes by the complex row-filter response and uses a relative 0.015 Tikhonov term on mask amplitude. In one physical 128-square tile the normalized cold drive at +50 ps²/km residual in each native spool dropped from 79.70 for the exact inverse to 0.0721, compared with 0.0629 at zero residual. At −10 ps²/km the analogous figures were 0.21295 and 0.0630. The in-band static field residual after finite-gate refinement was 1.73% in the +50 bounded case. These tile figures measure mask norm before propagation. The full signed-dispersion study propagates the produced light, including exterior fields, through both nonlinear stages. [Independent tile diagnostic](probe.json) · [Qualified operating-point runner](qualify.py)

At −10/−10 ps²/km calibrated residual dispersion, the lower-row-gain full optical replay costs 181.44 fJ/MAC and returns 16.23% / 24.27% RMS with +0.011 dB minimum local gain. The matched zero-residual case costs 180.68 fJ/MAC at 16.19% / 24.21%. At +50/+50 the cost rises to 200.27 fJ/MAC, 16.79% / 24.99% with a +0.025 dB minimum and 5.48 W maximum sampled DFG power. All three use the same electrical price assumptions and area geometry. [Zero](qualified-quiet-held-zero.json) · [−10/−10](qualified-quiet-held-neg10.json) · [+50/+50](qualified-quiet-held-plus50.json)

Further lowering the row setpoint from 41.75 to 40.45 dB increases the matrix-pump command needed at the prepared-port brightness. Two independent dense holdouts reach 222.50 and 222.34 fJ/MAC. Their one-stage / two-stage field errors are 16.34% / 24.74% and 16.31% / 24.49%, with minimum sampled gain of +0.062 and +0.017 dB respectively. The additional pump demand gives little improvement in cascade fidelity. [First holdout](strict-held1.json) · [Second holdout](strict-held2.json)

### Concentrated input

The same concentrated-input test was also run with shorter input and row OPA guides (0.68 mm and 3.0 mm), allowing stiffer pumps at the same gain, and with the row gain set to 51 dB. The peak 1 mm DFG drive fell to 4.55 W, and the mean energy to **136.03 fJ/MAC**. Field error remained **33.49% / 53.10%** and the weakest local gain was −1.856 dB. The 43 dB row control used 200.86 fJ/MAC and had 39.34% / 70.96% error on the same concentrated matrices and vectors. The stronger amplifier improved dynamic range but still gave substantial error on these orthogonal targets. [Higher-capacity amplifiers](focused-capacity.json) · [Matched concentrated control](balanced-A-focus.json)

### Two balanced arrays sharing a pump

Two copies accept independent native vectors on the same arbitrary real W and issue one pair per 6.7 ns. With separately programmed returns, the two arrays cost 153.15 fJ/MAC and achieve 16.33% / 24.60% field RMS. Sharing the 64 weight banks drops this to 112.99 fJ/MAC but worsens the aggregate RMS to 19.67% / 29.81%. Lane B alone reaches 22.74% / 34.87%, compared with 16.13% / 24.08% on A. The largest first-read distortion of the pump relative to passive travel is 0.203%. Device mismatch in transferring the programmed real projection matters even when the resident pump itself is weakly depleted.

Both use 128 total matrix guides and 626.02 useful TOPS at continuous issue. The independent/serial packed layouts occupy 1,185.02 / 1,201.59 mm² respectively. The latter includes 64 short high-band links and 64 active phase trim sites, with 1 mW holding power per site in its electrical price. One 1,024-square W on the shared pair corresponds to 872.66 independently specified real coefficients/mm². The second vector increases throughput on that same W. Its installed feedback coefficient is 0.593 versus approximately 0.65 for the independent control, both chosen from their passive paths before this test. There are 96 total vectors per matrix load. [Independent pair](paired-control.json) · [Physically cascaded pumps](paired-shared.json) · [Independent area](paired-control-area.json) · [Serial area](paired-shared-area.json)

A common weight mask computed from measured responses of both arrays can share the mismatch between lanes. A forward model translates B’s desired spectrum through the known pump route back to A, and averages the two commands on the same 267 pump teeth. The calibrated model installs a second native dump per link, assumes 0.85 dB high-band insertion and charges 5 mW on each of the 64 active trim sites. Reacquiring the calibration on every W uses 320 nJ during 1 µs of additional time. One held-out three-pair replay gives **118.75 fJ/MAC**, **18.10% / 27.39%** aggregate RMS and minimum sampled gain of −0.069 dB. Lane A gives 17.41% / 26.53% and B gives 18.78% / 28.28%. The modeled common command differs from each chip’s ideal by about 6.2% on the first W and 8.0% on the second. The greatest first-DFG pump distortion is 0.205%. At 96 vectors per W, useful throughput falls to **152.34 TOPS sustained** for 626.02 during the active burst. Packed area is **1,203.35 mm²**, or 0.1266 sustained TOPS/mm². The numerical transfer assumes separate chip characterization. An optical implementation still needs to demonstrate the acquisition precision and time. [Physical trace](paired-joint.json) · [Link assumptions](paired-joint.link.json) · [Area and scheduling](paired-joint-area.json)

### Short-delay interferometer and finite-packet limit

A quadrature asymmetric Mach–Zehnder interferometer with $T/132=0.316$ ps differential delay supplies two complementary spectra. Sending each output to four tiles and advancing the signal loop by $2T/132=0.631$ ps per visit lets the row projection recover the independent even and odd Fourier coefficients from the mirror pump pair. It uses the same 64 matrix guides, 267 pump addresses and 66 visits. The complete 1,024-dimensional basis gives $1.45\times10^{-14}$ RMS or less on each independently dense matrix. Both the complex paired and real central inverse have condition number 1.

The tradeoff is 41.04 ps of accumulated walk against a 41.67 ps packet. The best tested centered delay placed only 33 of 66 complex pump samples on some parts of an unduplicated packet. Even granting each illuminated sample an arbitrary complex number, a direct instantaneous output observer has a 44.6% expected dense-row RMS floor. The calculation excludes optical filtering across time, which can redistribute the field. A duplicated input restores temporal coverage and needs the extra physical guard and optical energy. This proposal has an ideal basis proof and a timing screen. It has no metered candidate energy. [Full-basis and timing calculation](short-interferometer.json)

## SFG write and reverse operation

For a real-port error $G$, $\mathcal P(G)=G$ and the projection is self-adjoint in the real inner product. With forward Fourier phase $D_m[j]$, the ideal complex pump gradient in the normalization above is

$$
\nabla_{P_m[p]} L = 2\!\!\sum_{\substack{j\ {\rm even}\\k+j=p}} G_k\,x_j\,\overline{D_m[j]} .
$$

SFG directly produces the summed frequency $k+j$. Its input branch must apply the conjugate Fourier phase. The input adjoint likewise needs the reverse DFG transfer followed by Hermitian completion of a field whose odd bins start dark. Two independent ideal tiles passed the pump directional-derivative check below $7\times10^{-16}$ and the input-adjoint check below $2.2\times10^{-14}$. The 64-guide physical results above cover **forward reads only**. Reverse routing, the SFG update's physical spectral transfer, optical register writes, and backpropagation through a saturated PSA require separate validation. [Gradient checks](basis.json)

For a rank-one update of the logical real matrix, the ideal Fourier-normalized SFG sum can also be read back as a changed physical weight mask. Both selected input parities were checked across a tile's full basis, giving relative update errors below $1.9\times10^{-14}$. The physical loss- and dispersion-compensating inverse can differ from the adjoint applied by a reciprocal SFG pass. Its actual injection phase, scale, register write and recalibration must be characterized for a native online update. [Direct ideal update/readback](balanced-basis.json)
