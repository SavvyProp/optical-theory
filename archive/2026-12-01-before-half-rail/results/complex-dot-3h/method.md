# How one complex row is calculated

A native rail carries 128 independently chosen complex numbers. Its optical field at tooth $j$ has amplitude $|x_j|$ and phase $\arg x_j$ relative to the shared comb reference. Four rails carry 512 coordinates and eight carry 1024. The default grid has 132 slots at 24 GHz pitch, with two guard slots at each edge. Across the 128 occupied teeth the center-to-center span is 3.048 THz.

For example, row 27 of a 512-dimensional matrix has four sets of weights. Its first guide receives input coordinates 1–128 and the first 128 weights of row 27. Its second guide receives coordinates 129–256 and the next 128 weights of **the same row**. The third and fourth guides do the same with their own input coordinates. The traveling partial-sum field adds the four contributions. A second row has independent weights and its own partial sum. [One-row drawing](one-row.svg)

## What light enters a guide

Let $f_j$ be an input frequency and $b_i$ the intermediate frequency selected for row $i$ during this step. The 128 weight tones enter at $f_j+b_i$. Their programmable fields are proportional to $\overline{A_{ij}}$, including the fixed calibration of that guide and its optical path. DFG produces the product of each weight field and the conjugate of the corresponding input field. All 128 matched pairs land at $b_i$ and add as fields. The other pairs land at different frequencies. The finite-interference filter in the simulation passes their measured-model residual into the optical output. The unconsumed high-band weight pulse goes back to that guide's off-chip weight memory through a coherent refill coupler. [Weight compiler](complex_mvm.py) · [Loaded three-wave propagation](finite_complex.py)

The intermediate row field is proportional to $\overline{\sum_j A_{ij}x_j}$. A common single-carrier pump sends this field through a frequency-nondegenerate parametric converter. Its **other sideband** is the conjugate, proportional to $\sum_j A_{ij}x_j$. Programming the intermediate rows in reversed tooth order places each result on its original native tooth. Every output tooth has its own freely chosen complex value. With a converter on the common output bus, one physical guide handles successive rail words. An optical switch tree and fixed delays deliver them simultaneously on the external rails. The search also distributes output gain among two or three guides with one frequency-converting step. [Finite-band output model](sideband.py) · [Shared converter and output timing](shared_output.py)

The optical frequency separation between the centers of the input and intermediate combs is $(131+2g)\times24$ GHz for the 128-tooth port. Here $g$ is the simulated sideband guard setting. For $g=24$, the separation is 4.296 THz. The actual input, intermediate and matrix-pump frequencies enter the phase-mismatch calculation. The output filter must reject the surviving intermediate field as well as separating the high-frequency pump. [Band and grating calculation](finite_complex.py) · [Passive coupler-lattice alternative](filters.py)

## Using the conjugated field in the next MVM

With the complex weight matrix $P$ on the high-frequency pump, the ideal weighted DFG operation is $D_P(x)=P\overline{x}$. A single stored program obeys $D_P(ix)=-iD_P(x)$ for every input, whereas a complex MVM obeys $A(ix)=iAx$. Programming $P=\overline A$ gives the full result in conjugated form, $\overline{Ax}$. A downstream circuit can use that field directly if its input convention allows it.

For two consecutive complex MVMs with target matrices $A$ and $B$, program the first weight bank with $\overline A$ and the second with $B$. The two optical fields are

$$
z_1=\overline A\,\overline x=\overline{Ax},\qquad
z_2=B\overline{z_1}=BAx.
$$

One complex field per coordinate suffices. In the alternating-band option the first bank sends native input tooth $f_j$ to neighboring row tooth $b_i$ with a pump at $f_j+b_i$. The second accepts that tooth order and uses a pump at $b_j+f_i$ to return row $i$ to its native tooth. The finite-guide simulation retunes the grating reference in each band direction and propagates the emitted waveform into the next stage. [Alternating-band and native-band simulations](conjugate-output/README.md#isolation-and-operation-across-two-stages)

For the standalone conjugated-output circuit, set the row frequency directly to $f_i$ and use the pump at $f_j+f_i$. Type-II mode separation sends the partial result and residual input onward in separate paths. A shared amplifier routes the through band to the output. The programmable interface accepts $A$ for $T_A(x)=\overline{Ax}$ and $\overline B$ for a second circuit intended to produce $BAx$. The simulation includes coherent input leakage, routing loss and amplifier energy. [Optical layout](conjugate-output/native-output.svg) · [Reproduce a supplied-array run](conjugate-output/README.md#running-the-multiplier)

## Which light is reused

- **Weights.** Each matrix guide has its own logical sequence of weight packets. At $m$ simultaneous rows it stores $N/m$ packets and needs 128 weight teeth per packet on the default port. The union of distinct pump frequencies changes with its small group of output carriers. Each subsequent vector reuses the sequence. The model fills and replenishes the pump using its actual simulated return.
- **Inputs.** A passive split-and-delay network supplies copies of the same vector on successive steps. Another design taps a stored input into a short burst of copies. A third recombines the native light emerging from the guides and returns it to one input loop per rail. Its signal is propagated across actual steps. Strong distortion in return-loop variants disqualifies them from a high-precision comparison.
- **Nearby rows.** An input copy can visit several successive rows with independent weights. At every guide the native signal continues to the next such row, while the intermediate field continues along its own row to the next input rail. The forward solver carries both emerging fields and the depleted pump. The optimizer pays for alignment delays across these rows, signal attenuation and unwanted nonlinear changes in the reused field. [Input and output routing](routing_complex.py) · [Coherent input return](return_loop.py)

## What the models measure

One $N\times N$ call earns $N^2$ **complex MACs**. The primary metric is fJ per complex MAC. Multiplying the complex MAC rate by eight gives a conventional real-operation-equivalent TOPS figure, with four real multiplications and four real additions per accumulated complex product. Dense operands have independent real and imaginary parts. The generality test addresses every matrix entry with both quadratures. Strong-signal replay uses dense matrices with mean row energy one, at 500,000 input photons per complex coordinate unless a sensitivity explicitly changes it. [Ideal basis and frequency-convolution test](basis.json) · [System simulator](system_run.py)

Both optical reference planes use the same rail order, teeth, pitch, polarization after the output mode coupler, brightness scale and pulse envelope. Rectangular packets and power-complementary tapered packets are separate candidates. For a taper the squared envelopes of adjacent periods add to one, so the 128 carrier modes remain orthogonal and every coordinate has the same photon budget. Two-stage results send all emitted time samples, including the fields in the guard intervals, directly into the next independently weighted optical stage. A numerical wavelength selector, detector or rewritten input spectrum between stages would change this experiment. [Optical port and matched coordinate measurement](pulse.py)

Field RMS is $\lVert E_{\rm emitted}-E_{\rm ideal}\rVert_2/\lVert E_{\rm ideal}\rVert_2$ over every output rail and the core plus two guard intervals. Coordinate RMS measures the 128 occupied optical modes per rail. Gain is the norm-referenced complex projection onto the requested output. Each comparison reports the weakest measured local gain and distinguishes it from an indefinitely lossless cascade. Energy includes on-chip supplied matrix pumps, recycled gain pumps and RF driver electricity. The main comparisons reuse a matrix for 96 independent vectors. Prepared input light, upstream laser/delivery electricity, external storage area, programming/control power, packaging and cooling sit outside the primary ledger. A separate area calculation tests 127 µm external port pitch on all four sides. [Area and RF calculation](routing_complex.py)

## Physical evidence

The type-II matrix card uses the group-index-matched reference geometry and its calculated 5.6 W⁻¹ cm⁻² normalized SFG coefficient. The favorable loss case uses 0.5 dB/cm in each native polarization and 1 dB/cm in the pump band. The fabricated type-II coupon had much higher native loss. The material sensitivity keeps these assumptions identifiable. [Kumar et al., type-II measurement and geometry](https://doi.org/10.3389/fphot.2022.951949) · [Archived measured and projected material cards](../../archive/eight-rail-energy-3h/materials/cards.json)

Frequency-nondegenerate PPLN gain and coherent idler conversion have experimental precedents. A PPLN module measured 10.5 dB phase-insensitive gain and more than 14.2 THz three-dB bandwidth at 1.03 W pump power. Another thin-film experiment measured up to 13.9 dB continuous-wave telecom gain. The higher per-guide gain, recirculating ps pump, saturated dynamic range, filter performance and rail-to-rail phase registration used together here are device projections. [Broadband phase-insensitive gain in a PPLN module](https://pmc.ncbi.nlm.nih.gov/articles/PMC12297349/) · [Thin-film telecom gain measurement](https://doi.org/10.1364/OPTICA.565112) · [Open manuscript](https://arxiv.org/abs/2411.10721) · [Measured pump phase noise transferred to the converted idler](https://pubmed.ncbi.nlm.nih.gov/38858988/)

The more compact layouts assume a separate low-loss routing layer, with two transitions and 0.0021 dB per crossed guide as a design allowance. Dense optical sites assume 10 µm nonlinear-track pitch with shared empty space and external fiber weight storage. The wider component allocation includes individual device envelopes. The physical pump facets, package and routing method can determine the chip size even when the nonlinear tracks occupy much less space. [Multilayer silicon/SiN crossings](https://doi.org/10.1364/OE.25.030862) · [Component area assumptions](../../archive/eight-rail-dot-1h/layout/routing.py)

A closer pulsed telecom precedent measured 38.3 dB maximum *signal* gain and a conjugate idler within approximately 0.2 dB of the amplified signal in a 20 mm PPLN guide. The experiment used cascaded SHG and DFG, 130 ps pulses at 10 MHz and approximately 12.6 W peak telecom pump power. Its measured spectral gain varied with wavelength. It provides evidence for the pulsed gain scale. The simultaneous broadband complex load, short converter, direct high-band pump, fast repetition and phase-stable recirculation in the simulated multiplier require separate measurements. [Sua, Chen and Huang, 2018](https://doi.org/10.1364/OL.43.002965)

At the native bandwidth scale, a communications experiment filtered and flattened a 25 GHz electro-optic comb over 3.3 THz. NICT also reported 650 wavelength channels on a 25 GHz grid. These results support the choice of frequency spacing and span. The proposed programmable, recirculating weight packets operate in the high band and require their own phase, power and noise measurements. [3.3 THz electro-optic comb experiment](https://www.nature.com/articles/s41467-024-51103-4) · [NICT 25 GHz comb experiment](https://origin-www.nict.go.jp/en/press/2024/10/04-1.html)

## Weight count

On the default port, a single row path needs **128 independently programmed pump tones in any one guide on any one visit**. With one output tooth per visit, shifting the row carrier by one also shifts the entire pump packet by one tooth. A physical guide covering one, two or four adjacent carriers therefore needs access to 128, 129 or 131 distinct frequencies over its schedule. Across the entire array, the union is 255 distinct pump frequencies over 6.096 THz. Spatially and temporally independent packets supply all 262,144 or 1,048,576 complex matrix entries. [Row and pump address compiler](complex_mvm.py)

A passive star can combine all rail contributions at once, or can combine several shorter chains. The passive combiner divides the field sum by the square root of its port count. The compiler increases the programmed pump amplitudes to pay this loss. Reusing the signal in nearby rows is an independent choice. [How two rows are wired](two-rows.svg)

A 1024 alternative used four rails with 256 occupied teeth at 12 GHz for both input and output. Their occupied span was 3.06 THz and the weight array used up to 511 distinct pump frequencies across guides. An independent six-vector test gave 9.30 fJ per complex MAC, 25.1% / 34.6% one-stage / two-stage field error, −0.30 dB weakest local gain, 517 nonlinear guides and 191 mm² of dense sites. [Wider native-port replay](validation/052a-wideport-1024.json)

## Operating range, clock and calibration

The main port uses a flat phase reference. A separate control chooses a fixed quadratic reference phase $C_j=\exp(i\pi j^2/128)$ at both ends. Physical tooth $j$ then carries $C_j x_j$ and the weight compiler programs $C A C^\dagger$. This spreads the optical power of common equal-coordinate vectors across a word. An input proportional to $\overline C$ can still add all tones in phase. The reference can be built into the supplied comb. Changing the reference of an existing external link would require an additional optical phase filter.

The quadratic reference gave 25.7% one-stage field RMS on an equal-coordinate 1024 input. A vector with the phases that cancel this reference gave 49.6%. The corresponding dense-input controls gave 24.8% with the quadratic reference and 24.4% with a flat reference at the same settings. [Equal coordinates](validation/030-phase-reference-1024.json) · [Reference-canceling input](validation/031-phase-reference-1024.json) · [Dense chirped control](validation/032-phase-reference-1024.json) · [Dense flat control](validation/033-phase-reference-1024.json)

The fast issue interval is the time between admitted vectors once the optical delays are full. A physical pump loop holding one complete program must return each packet at this interval. A longer loop can be served at its own rate. It can also hold multiple independent copies of the program to sustain a higher issue rate. For a 96-vector burst, twelve copies give eight reads per copy and six copies give sixteen. The cold, eight-read, sixteen-read, 96-read and steady replenishment columns in the performance ledger price this distinction at each measured operating point. The steady column is an energy extrapolation. The longest simulated traces span 96 independent input vectors per matrix. [Energy and timing calculations](report.py)

At 1,542 nm, 500,000 photons contain about 64.4 fJ per input coordinate. Counting the optical energy of a newly supplied, unit-brightness vector once would add about 0.126 fJ per complex MAC at 512 or 0.063 fJ at 1024, at unit source efficiency. A directly connected preceding optical stage supplies this field at the stated boundary.

Explicit cold-start runs filled the pumps anew for each input. For the standard designs with one amplifier per input rail and one output converter, they gave 36.40 fJ per complex MAC at 512 and 31.15 at 1024. Both used two sample vectors per matrix. The independent 96-vector records give nearly the same fresh-fill energy when their measured cold and refill terms are reweighted to a single read. [Cold 512 replay](validation/055-fresh-weight-512.json) · [Cold 1024 replay](validation/056-fresh-weight-1024.json)

The calibration alternatives use two optical quadratures. Weak single-tone pilots give the linear and conjugate transfer of each band. Dense pilots at the intended optical brightness also capture the average change in transfer when the gain pump depletes. Their fixed calibration data come from an independent population before the test matrix acts. The weight-writing sensitivity quantizes each packet's amplitude and phase and applies fixed tooth-wise residual errors across its reads. [Pilot model](sideband.py) · [Weight writing and propagation](finite_complex.py)

The fiber-sharing comparison pairs the weight packets of two guides on separate input branches at the same time. They share one polarization-maintaining fiber loop and retain independent coefficients. The solver propagates both polarizations of the actual returned pumps through a lossy two-channel transfer, including leakage, residual differential group delay and differential phase fluctuation. The fixed refill can include the neighboring packet's frequencies. For 128 simultaneous rows and eight signal visits this requires up to 136 pump tones per refill polarization. The no-sharing control uses the same batch, row grouping, matrix and random seed. [Paired pump solver](pump_pair.py)

A silicon nitride polarization splitter near 780 nm demonstrated approximately 30 dB extinction near its design wavelength. The measured through port exceeded 15 dB over 18 nm and the cross port exceeded 20 dB over 50 nm. The fiber comparison assumes an assembly redesigned around this multiplier's high-band center, plus a matched fiber return. Its nominal sensitivity uses 1 dB loss per end, 20 dB effective round-trip extinction, 25 fs residual differential group delay and 0.025 rad differential phase noise. The layout allowance is 0.6 mm of assembly length at each fiber end. Additional fiber matching and packaging occupy external space. [Gallacher et al., measured near-visible splitter and rotator](https://doi.org/10.1063/5.0077738)

## Running a supplied matrix

From this directory, the ideal compiler accepts arbitrary complex NumPy arrays. Input coordinates may be one vector or a batch.

```python
from complex_mvm import Port, RowMultiplier

port = Port(A.shape[0], teeth=128)
chip = RowMultiplier(A, port, rows_per_step=64)
output_combs = chip.propagate(port.encode(x))
y = port.decode(output_combs)
```

The physical simulator also accepts supplied arrays. Repeating the matrix argument connects another optical stage. The output NPZ contains the decoded complex coordinates, all native combs and the actual time samples. The receipt carries the pump/RF budget, part counts and errors relative to the requested products.

```bash
OPENBLAS_NUM_THREADS=1 python -B system_run.py \
  --matrix A.npy --matrix B.npy --input x.npy \
  --design-file design-512.json \
  --out receipt.json --fields optical-output.npz
```

Use the matching 1024 design file for a 1024-coordinate input. A complete validation receipt is also accepted by the same command. The numerical code requires NumPy, SciPy and a C compiler for the archived three-field propagation kernel. A supplied vector can have shape `(N,)` and a batch can have shape `(batch, N)`. Each input with unit mean squared coordinate amplitude has the declared photon brightness. An end-to-end check supplied a complex phase permutation followed by a dense complex matrix at both sizes. It independently decoded the saved arrays and reproduced the reported coordinate errors. [Supplied-array check](supplied-array-check.json)

The default settings above select the one-output-guide design tested over a full 96-vector reuse cycle. To run the lowest-energy selections on the standard 128-tooth, 24 GHz port, pass the corresponding settings file to the same command. [512 lowest-energy settings](design-512-lowest-energy.json) · [1024 lowest-energy settings](design-1024-lowest-energy.json)

The shared output collector is simulated across a full vector period. Only the three-word aperture around a converter pump pulse is passed to the nonlinear solver. An audit measured the energy remaining in every unpumped interval before conversion. The largest corresponding field bound was 0.071% at 512 and 0.055% at 1024 on three vectors. After demultiplexing, the estimated power in the rest of the issue period was 0.022% and 0.032% of core power. The two-stage accuracy comparison propagates the core plus both guard intervals. [512 time-interval audit](validation/041a-interval-512.json) · [1024 time-interval audit](validation/041a-interval-1024.json)

With noise disabled and the same input words, doubling the temporal sample density changed one-stage field RMS from 15.71% to 15.78% at 512 and from 18.35% to 18.30% at 1024. Both energy estimates moved by less than 0.001 fJ per complex MAC. [512 base grid](validation/061-spectral-grid-512-4.json) · [512 doubled grid](validation/062-spectral-grid-512-8.json) · [1024 base grid](validation/063-spectral-grid-1024-4.json) · [1024 doubled grid](validation/064-spectral-grid-1024-8.json)

## Running a new search

From this directory, the following opens a separate results directory, seeds the two sizes with the saved designs, and runs the guide, amplifier, and complete-system searches for three active hours.

~~~bash
python -B campaign.py --output /tmp/new-complex-mvm --hours 3 --workers-per-size 3
~~~

Running the same command resumes unfinished trials. The size-specific search fits gains and mutates the observed energy, field-error, guide-count, occupied-site and package-area candidates. A session can contribute a new circuit by writing a JSON object with a `design` field to `proposals/512-NNNN.json` or `proposals/1024-NNNN.json` inside the run. The number is the next unstarted trial from the corresponding progress file. A queue entry can also specify independent validation inputs and two optical stages. This campaign's numerical and session-proposed revisions are both recorded. [Launcher](campaign.py) · [Candidate search](search.py) · [Decision history](decisions.md)
