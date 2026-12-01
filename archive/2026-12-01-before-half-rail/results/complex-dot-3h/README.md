# One tooth per complex coordinate

The multiplier supports **$y=Ax$** and **$y=\overline{Ax}$** for an independently programmable complex matrix. One optical tooth carries one complex number. Its field amplitude and phase encode the magnitude and phase of that number. Inputs and outputs use the same rail order, tooth frequencies, polarization and phase convention.

For $\overline{Ax}$, each row generates its conjugated dot product directly on the final tooth and the shared amplifier preserves its phase. The 1024 design reached **5.61 fJ per complex MAC** with **24.3%** one-stage field error. The ordinary $Ax$ circuit reached **4.85 fJ** and **21.4%** when given the same gain settings. The drawings below show the original $Ax$ circuit. [Conjugated-output optical schematic](conjugate-output/native-output.svg) · [512 and 1024 comparison and runnable settings](conjugate-output/README.md)

![1024 × 1024 optical architecture. The blue input rails visit successive rows, the green partial sums run across the rails, and each guide returns its purple weight comb to its own fiber loop.](architecture-1024.svg)

The highlighted guide on rail 8 uses **row 1, columns 897–1024** on step 1. Its residual weight comb returns to its fiber loop. On step 2, the next packet supplies **row 129, columns 897–1024** to the same guide. The 512 × 512 circuit has four input rails. Its shared output converter is followed by two native-band gain guides. The drawings show the optical connections and one representative group of eight rows at each size. [Open the 1024 × 1024 schematic](architecture-1024.svg) · [Open the 512 × 512 schematic](architecture-512.svg)

To make **output 7** at 1024 × 1024, guide 1 multiplies inputs 1–128 by weights 1–128 of **row 7**. The 128 products add at one difference frequency. Guide 2 receives inputs 129–256 and the next 128 weights of row 7. It adds their contribution to the same optical field. Six more guides finish row 7. At 512 × 512, four guides finish a row.

$$
y_i=\underbrace{\sum_{j=1}^{128} A_{ij}x_j}_{\text{input rail 1}}+
    \underbrace{\sum_{j=129}^{256} A_{ij}x_j}_{\text{input rail 2}}+
    \cdots+
    \underbrace{\sum_{j=N-127}^{N} A_{ij}x_j}_{\text{last input rail}}.
$$

At each striped guide, optical couplers bring the input comb, row partial and weight pump into one waveguide. At its far end the input goes to the next row, the partial goes to the next input rail of the same row, and the residual weight pump returns to storage. [Inside one guide and its weight loop](guide-ports.svg) · [Follow one complete row](one-row.svg)

Each weighted guide performs difference-frequency generation (DFG) directly. The source supplies the weight tooth at $f_j+b_i$. Mixing it with input tooth $f_j$ produces the row frequency $b_i$. The generated phase is the weight phase minus the input phase. With the pump programmed to the conjugate of the complex coefficient and calibrated for the optical path, the row therefore accumulates $\overline{y_i}$ in a neighboring band. **One shared output DFG guide** conjugates the 128 finished row fields together and returns each $y_i$ to its native tooth. A timed switch and fixed delays bring the finished rails to the output together. [Optical model](method.md) · [Feeding the conjugated field to a second MVM](method.md#using-the-conjugated-field-in-the-next-mvm)

| Matrix | Input rails | Rows produced at once | Weight steps | DFG matrix guides | Weight packets stored per guide |
|---|---:|---:|---:|---:|---:|
| 512 × 512 | 4 × 128 teeth | 128 | 4 | 512 | 4 |
| 1024 × 1024 | 8 × 128 teeth | 128 | 8 | 1,024 | 8 |

For example, 1,024 guides × 8 stored packets × 128 complex weights per packet accounts for all 1,048,576 entries of the larger matrix. Every entry has independent amplitude and phase.

In the 128-row design, step 1 produces rows 1–128, step 2 produces rows 129–256, and so on. The input vector stays the same throughout those steps. Each guide receives its next 128-tooth weight packet from its own loop. Its 128 tooth frequencies are fixed across steps. Taken together, all the guides use 255 distinct pump frequencies because different output teeth require different frequency offsets. The lower-energy designs also let the surviving light from one input rail visit eight different rows. Each of those rows keeps its own weights and partial sum. [Follow an input through two rows](two-rows.svg)

In a controlled 512 comparison, that eight-row reuse reduced the energy from 31.0 to 11.3 fJ per complex MAC. Brightness, matrices, input vectors and gain settings were identical. Both configurations gave roughly 18% one-stage and 25% two-stage field error. Reusing the input allowed a smaller spatial split and lowered the weight-pump power needed to reach the same output. [One row per input copy](validation/003-same-settings-single512.json) · [Eight rows per input copy](validation/001-baseline512.json)

## The simplest circuit

The input goes through passive splitters and fixed delays. The chip contains the weighted DFG guides and one shared output DFG guide. The model uses 8.5 mm weighted guides and 128 rows per step. Each design below ran two independent, dense, complex matrices on twelve held-out vectors. The field-error columns compare the entire emitted optical packet with the ideal result. [512 replay](validation/passive-input-512.json) · [1024 replay](validation/passive-input-1024.json)

| Matrix | Nonlinear guides | fJ / complex MAC at 96 reads | fJ / complex MAC at 1 read | Field RMS after one / two matrices | Weakest local gain | Occupied optical sites |
|---|---:|---:|---:|---:|---:|---:|
| 512 × 512 | 513 | 8.26 | 37.2 | 20.5% / 28.4% | −0.29 dB | 148 mm² |
| 1024 × 1024 | 1,025 | 11.10 | 51.7 | 20.6% / 28.6% | −0.73 dB | 267 mm² |

The parts model also counts the passive optical routing. The 128-row collector has 512 couplers at either size. The passive input distribution uses 72 couplers at 512 and 176 at 1024. The timed output uses four or eight electro-optic sites, respectively.

Both passive-input designs require 42 dB nominal output gain. Adding a small amplifier to each input rail brightens the signal before it is split. This reduces the energy of the programmed weight pumps, especially at 1024. Another option divides the shared output gain among three guides. The first converts the completed comb to the native band and the next two amplify that comb. [Energy breakdown, part counts and independent comparisons](qualification.md)

## Lower-energy circuits using the same rows

| Matrix | Input gain per rail | Shared output | Tested vectors per matrix | fJ / complex MAC at 96 reads | Field RMS after one / two matrices | Nonlinear guides | Occupied sites |
|---|---:|---|---:|---:|---:|---:|---:|
| 512 × 512 | 7 dB | One 37 dB guide | 96 | 8.57 | 18.5% / 26.4% | 517 | 160 mm² |
| 1024 × 1024 | 8 dB | One 39 dB guide | 96 | 7.10 | 18.4% / 26.0% | 1,033 | 292 mm² |
| 512 × 512 | 8 dB | Three 13 dB guides | 24 | 7.22 | 19.5% / 29.0% | 519 | 166 mm² |
| 1024 × 1024 | 8 dB | Three 13 dB guides | 16 | 6.83 | 19.3% / 29.0% | 1,035 | 298 mm² |
| 1024 × 1024 | Two 8 dB guides in parallel | One 39 dB guide | 8 | 6.45 | 17.7% / 24.7% | 1,041 | 338 mm² |

The lowest-energy 1024 result in the comparison uses a splitter at each input rail followed by one amplifier in each arm. Each amplifier handles half the input power. After retuning the amplifier length and weight-pump drive, its matrix pumps used 3.47 fJ per complex MAC on eight independent vectors. The two input amplifiers per rail cost 1.93 fJ, the shared output converter 0.85 fJ, and RF switching 0.19 fJ. Its weakest local gain was −0.40 dB. The initial fill gives 28.0 fJ for a fresh matrix every vector. [Settings, stage errors and energy breakdown](validation/045-split-input-gain-1024.json)

Both three-guide settings use 8.5 mm weighted guides, one 1.7 mm preamplifier per input rail and a single output path with 6.0 mm, 6.0 mm and 2.1 mm guides in sequence. [512 settings](design-512-three-output.json) · [1024 settings](design-1024-three-output.json)

The full 96-vector traces for the one-output-guide designs gave 16.8% / 25.3% decoded-coordinate error at 512 and 16.5% / 24.7% at 1024. The weight-pump field stayed within 0.34% of its programmed value across these traces. The weakest local transfers were −0.42 and −0.40 dB, respectively. [512 complete pump-reuse trace](validation/long96-512-shared.json) · [1024 complete pump-reuse trace](validation/long96-1024-shared.json)

A 1024 comparison with one 40 dB converter per output rail came closer to unity gain across the full 96-vector test. Stage-mean gains were +0.36 and +0.10 dB, and the weakest local gain was −0.103 dB. It used 8.60 fJ per complex MAC, with 22.6% / 30.8% field error, 1,040 nonlinear guides and 345 mm² of occupied sites. [96-vector per-rail-output replay](validation/long96-1024-primary.json)

At 1024, the three-guide output used **29.9 fJ per complex MAC with a fresh matrix for every vector**, 9.51 at eight uses and 6.83 at 96 uses. Its weakest sampled local gain was −0.17 dB. The native-band amplifiers change the pump energy available to the computation. The qualification tables give the matrix, input-amplifier, output and RF costs separately. A published thin-film lithium-niobate device achieved 13.9 dB continuous-wave gain. The short broadband guides, simultaneous 128-tooth loading and recirculation proposed here still require a device measurement. [1024 three-guide replay](validation/confirm-three-output-1024.json) · [Chen et al., telecom gain measurement](https://arxiv.org/abs/2411.10721) · [Detailed operating points](qualification.md)

A faster 1024 single-converter schedule shortened the interval between row groups to three optical words. On seven held-out vectors it used 6.68 fJ per complex MAC, with 18.8% / 27.7% field error and −0.26 dB weakest local gain. The theoretical issue interval was 1.00 ns, or 1,048.6 trillion complex MACs/s, conditional on the memory keeping up. This version still requires 39 dB nominal gain in one output guide. [Fast single-converter replay](validation/043-fast-1024.json)

Using fewer row paths further reduces occupied space. A 512 circuit computing 64 rows per step used 261 nonlinear guides, 106 mm² and 9.91 fJ per complex MAC at 22.9% / 31.6% field error. At 32 rows per step it used 136 guides, 91 mm² and 17.8 fJ per complex MAC at 24.0% / 33.2% error. At 1024, a 64-row option at 32 GHz used 521 guides, 181 mm² and 12.78 fJ per complex MAC at 24.1% / 32.6% error. [512, 64 rows](validation/038-512-compact.json) · [512, 32 rows](validation/042c-compact-gain-512.json) · [1024, 64 rows](validation/041-1024-m64.json)

On the native 24 GHz port at 1024, a switched input tap and a short passive delay bank supplied the same input to successive rows. With 64 rows at once this used **521 guides, 201 mm² and 9.42 fJ per complex MAC**, with 25.2% / 35.5% field error. With 32 rows it used 265 guides, 129 mm² and 16.32 fJ, with 25.7% / 35.8% error. Both cases ran six vectors through two independent matrices. [1024, 64 rows on the 24 GHz port](validation/043b-mid-native-1024.json) · [1024, 32 rows on the 24 GHz port](validation/043a-compact-native-1024.json)

## Energy, precision and physical size

The energy budget includes the optical energy supplied to the matrix and gain pumps and the electrical switching energy. Each call earns $N^2$ complex MACs. The 96-read figure spreads the initial pump fill over 96 independent vectors arriving at the same matrix. Individual short replays estimate replenishment with their measured returned fields. Prepared input light, upstream generation and delivery, external fiber area and writing/control electronics are outside the comparison. [Method and device evidence](method.md)

With 128 rows at once on the 24 GHz grid, the four-word-per-step schedule can admit a new vector every 0.667 ns at 512 or 1.333 ns at 1024. These give 393.2 and 786.4 trillion complex MACs/s in a full pipeline. The weight memory must deliver its packet sequence at that rate. A common 6.708 ns interval gives 39.1 and 156.3 trillion complex MACs/s. Longer loops can hold several copies of a matrix, with a separate initial fill per copy. [Timing, power and reuse ledger](performance.csv)

Area here means occupied component sites with dense waveguide packing. At 128 simultaneous rows the passive design has 512 or 1,024 external weight loops. Giving every loop two 127 µm-pitch edge ports on a square die raises the package-driven area estimate to 1,078 or 4,303 mm². In a matched 512 test, pairing two weights on the polarizations of one fiber halved the weight loops and reduced that port estimate from 1,095 to 283 mm². The additional optical loss raised energy from 8.57 to 13.54 fJ per complex MAC. [One weight per loop](validation/047-fiber-pair-512.json) · [Two weights per loop](validation/048-fiber-pair-512.json)

For the 1024 design with input preamplifiers, the same change reduced the number of weight fibers from 1,024 to 512 and the square facet estimate from 4,370 to 1,128 mm². Energy rose from 7.10 to 11.32 fJ per complex MAC. Both eight-vector tests gave 19.1% one-stage field error. [1024 unpaired fibers](validation/049-fiber-pair-1024.json) · [1024 paired fibers](validation/050-fiber-pair-1024.json)

The ideal implementation exercised every matrix entry with both real and imaginary basis inputs. The physical error depends on the optical peak power of the operands and the propagation loss. An equal-phase 1024 input on the original flat-reference test gave 49% field RMS error in one stage. Two-stage propagation tests how accurately an independently programmed second matrix accepts the optical output. More stages, different input distributions and fabricated devices need their own error measurements. [Basis tests](basis.json) · [Quadrature rotation](physical-quadratures.json) · [Aligned-input test](validation/017-range-phase1024.json) · [Supplied NumPy arrays](supplied-array-check.json)

The primary material assumption is 0.5 dB/cm loss in each native band and 1 dB/cm in the weight-pump band. A 512 design retuned to 1.26, 0.70 and 1.73 dB/cm gave 9.28 fJ per complex MAC with 21.1% / 30.3% field error. The two attempts using the much higher propagation losses of the original type-II coupon both failed to find stable weight masks at these settings. The low-energy case requires low propagation loss and sufficient broadband gain in the same circuit. [Retuned moderate-loss test](validation/052a-retuned-moderate-512.json) · [512 coupon-loss test](validation/036-measured-coupon-512.json) · [1024 coupon-loss test](validation/037-measured-coupon-1024.json) · [Material study](https://www.frontiersin.org/journals/photonics/articles/10.3389/fphot.2022.951949/full)

To run a supplied matrix, use the complex Python API or load NumPy arrays into the optical simulator. Each operating point has a downloadable settings file. [Runnable examples](method.md#running-a-supplied-matrix) · [512 passive settings](design-512-passive.json) · [1024 passive settings](design-1024-passive.json) · [512 input-gain settings](design-512.json) · [1024 input-gain settings](design-1024.json)

## Search records

The search ran on November 30, 2026, from 10:39 AM to 1:43 PM New York time. The component worker resumed from a checkpoint during the run and completed 10,800 active seconds. It evaluated 1,068,038 weighted-guide trials covering 630,262 distinct settings, alongside 22,756 amplifier trials. The complete-system search varied the number of rows, rail width, tooth spacing, nonlinear lengths, input reuse, gain and timing. Independent replays of the selected settings continued after candidate generation ended. The energy and accuracy figures above come from full optical simulations. [Campaign counts](search-summary.json) · [Verified raw archives](raw-archive.json) · [Design decisions](decisions.md)

Of 542 complete-system candidate evaluations, 506 produced finite optical outputs and 36 failed the loaded weight-mask inversion. The successful evaluations cover 380 distinct circuit settings at 512 and 121 at 1024. The independent replay files and amplifier calibration runs are recorded separately. [All circuits, energy and errors](performance.csv)

The energy-at-precision table gives the lowest independently replayed energy for each error, gain and guide-count limit. The area table gives throughput density and the largest tested matrix under each occupied-area budget. [Energy at matched precision](energy-at-precision.csv) · [Area objectives](area-budgets.csv) · [Energy and error plot](performance.svg) · [Selected operating points](comparison.csv)
