# A complex DFG multiplier that emits the conjugate of Ax

Each output tooth carries the complex conjugate of one row’s dot product. The input and output have the same tooth frequencies, rail order, polarization at the external coupling plane and amplitude reference. The row guides generate the completed field on its final tooth. A shared amplifier then restores optical power while preserving the phase. [512 settings](design-512.json) · [1024 settings](design-1024.json)

![One 1024-coordinate row. Eight guides add eight different 128-term dot products at the final output frequency. Each guide receives its own weight comb. The finished rows share a phase-preserving amplifier.](native-output.svg)

## How a row works

Take output row $i$. In its first guide, the input comb supplies $x_1,\ldots,x_{128}$. The corresponding weight pump supplies $\overline{A_{i1}},\ldots,\overline{A_{i,128}}$, with calibrated path phases. For each input frequency $f_j$, the pump tooth is at $f_i+f_j$. DFG subtracts the input frequency and phase, so all 128 matched products add at frequency $f_i$. The second guide adds the next 128 columns of the **same row** to that same optical field. After all input rails, the tooth carries

$$
T_A(x)_i=\sum_{j=1}^N \overline{A_{ij}}\,\overline{x_j}
=\overline{\sum_{j=1}^N A_{ij}x_j}.
$$

The input and the accumulating row field share frequencies inside each type-II guide. They occupy orthogonal polarizations. A polarization splitter routes the input onward to another row and the row field onward to the next input rail. The high-band pump returns to that guide’s external weight loop. Row filters collect 128 distinct output teeth. At the shared parametric amplifier the circuit takes the amplified incident band. A mode coupler, timed switch tree and fixed delays deliver the combs on the native output rails. The input requires no phase reversal. [Optical schematic](native-output.svg) · [Row and pump compiler](../complex_mvm.py) · [Finite propagation and mode separation](../finite_complex.py)

| Matrix | Input rails × coordinates | Rows per step × steps | Matrix + input gain + output gain guides | Occupied optical sites | Ideal pipeline, trillion complex MAC/s |
|---|---|---|---|---:|---:|
| 512 × 512 | 4 × 128 | 128 × 4 | 512 + 4 + 1 = **517** | 165 mm² | 393 |
| 1024 × 1024 | 8 × 128 | 128 × 8 | 1,024 + 16 + 1 = **1,041** | 347 mm² | 786 |

All matrix guides are 8.5 mm long. Each receives 128 pump teeth per packet. Across the 128 row frequencies there are 255 distinct pump frequencies. A given guide stores four or eight packets, one for each row it serves on successive steps. The broadband output amplifier is shared across rail packets and has 41 dB nominal internal gain. The packed area counts two additional 0.44 mm polarization-routing sites per matrix guide at 10 µm pitch, alongside the archived couplers, phase trims, filters, delays and pump landings. External fiber storage and package escape are excluded. The rate assumes the memory can deliver a new set of weights every 166.7 ps. [512 component ledger](validation/native-512.json) · [1024 component ledger](validation/native-1024.json)

## Giving each output rail its own row generators

In the shared design, each row adds the contributions from eight input rails into one output tooth. The 128 row paths generate a complete 128-tooth comb for rail 1 in step 1, then a complete comb for rail 2 in step 2. The switch sends each whole packet to its assigned rail. Fixed delays align all eight packets for the next multiplier. [Shared-output timing](../shared_output.py)

An alternative permanently wires **16 row generators to each of eight output rails**. Each generator still uses eight DFG guides and sees all 1,024 inputs. Each rail produces 16 different output teeth in every step and fills all 128 in eight steps. On rail 1, generator 1 writes teeth 1 through 8 over the eight steps, generator 2 writes teeth 9 through 16, and generator 16 writes teeth 121 through 128. Rail 2 follows the same tooth schedule with the weights for matrix rows 129–256. Each guide needs 128 pump teeth in a packet and uses 135 distinct pump frequencies across its eight packets. The ideal schedule addresses every coefficient of the dense matrix and reproduces the one- and two-stage complex results to roundoff. [Schedule and coefficient check](rail_banks.py)

This removes the central destination switch. Each rail now needs a local wavelength collector and delays to bring its eight 16-tooth groups into one simultaneous comb. At the existing step interval of 166.7 ps, the earliest group waits 1.17 ns. Both layouts use **1,024 matrix guides**. Copying the two-guide output amplifier onto each rail gives 16 output gain guides and **1,056 total nonlinear guides**, including the 16 input amplifiers. The shared layout uses 1,042. Both arrangements amplify eight completed rail packets per vector when the amplifiers follow the collectors.

The shared destination switch accounts for **0.125 fJ per complex MAC** within the simulated 8.78 fJ operating point. The separate shutter accounts for another 0.069 fJ. Copying the archive’s eight-way interferometric collector onto each bank would give **750 couplers per rail, or 6,000 total**, versus 512 in the shared row collector. This count is specific to that filter design. Full optical energy and field error for the fixed-bank layout depend on the chosen collector’s loss, leakage and timing. [Routing model](../routing_complex.py) · [Shared-output reference](validation/split-gain-1024.json) · [Fixed-bank calculation](rail_banks.py)

## Energy and field accuracy

Each comparison sends the same eight independent complex vectors through two independently programmed dense complex matrices at each size, with 500,000 photons per input coordinate. The energy is per useful complex MAC, averaged over the two MVMs. The 96-read column amortizes the initial pump fill across 96 vectors using the modeled refill. The first-use column charges the entire initial fill to one vector. Both count matrix pumps, input and output amplifier pumps, and electrical switching at the chip. The external light source, delivery and control electronics are outside this budget. Field error is relative RMS over the optical waveform, including the guard intervals. Weakest gain is the smallest local coherent gain across these vectors and both stages.

| Matrix | Optical output and amplifier setting | fJ/complex MAC, 96 reads | fJ/complex MAC, first use | Field error, one / two MVMs | Weakest gain |
|---|---|---:|---:|---:|---:|
| 512 × 512 | Conjugated output on native teeth | **6.11** | 23.77 | 25.8% / 35.4% | −0.59 dB |
| 512 × 512 | Conjugated output, two shared gain guides | 8.30 | 33.72 | 21.8% / 31.3% | −0.19 dB |
| 512 × 512 | $Ax$, matched to the one-guide output | **5.66** | 21.61 | 22.7% / 31.8% | −0.64 dB |
| 512 × 512 | $Ax$, previous lower-energy settings | 7.21 | 29.31 | 19.3% / 28.2% | −0.21 dB |
| 1024 × 1024 | Conjugated output on native teeth | **5.61** | 22.86 | 24.3% / 33.6% | −0.55 dB |
| 1024 × 1024 | Conjugated output, two shared gain guides | **8.78** | 37.68 | **20.1% / 29.3%** | **−0.058 dB** |
| 1024 × 1024 | $Ax$, matched to the one-guide output | **4.85** | 19.22 | 21.4% / 30.0% | −0.66 dB |
| 1024 × 1024 | $Ax$, previous lower-energy settings | 6.45 | 27.96 | 17.4% / 24.3% | −0.48 dB |

The matched $Ax$ controls use the same matrix guide length, input and output gain, amplifier lengths, pump trim and timing. Their row fields occupy a neighboring band. Their shared 41 dB guide selects the generated conjugate sideband, providing both amplification and frequency return. The native conjugated circuits select the amplified through band and pay for extra same-frequency polarization separation at each weighted guide. At 1024 the matched circuits have the same 1,041 nonlinear guides. Changing which output of the last guide is used simplifies frequency routing. The simulated energy advantage over the older settings comes from retuning the gains. [512 matched $Ax$](validation/matched-gain-ax-512.json) · [1024 matched $Ax$](validation/matched-gain-ax-1024.json) · [All numerical trials](trials.csv)

At 1024 the 5.61 fJ divides into **2.47** for matrix pumps, **2.15** for input amplification, **0.79** for output amplification and **0.19** for switching, with rounding. The matched $Ax$ circuit spends the same **0.79** at the output. Its matrix pumps cost **1.71**, accounting for the **0.76 fJ** difference. At 512 the analogous matrix pumps cost **2.19 versus 1.73** and the two output guides each cost **1.62** in their respective circuits. A passive output with the requested brightness exceeded the tested pump-mask solver’s stable range at both sizes. A deliberately dim 512 run with the output amplifier removed had −37.3 dB weakest gain. The selected circuits retain one pumped output guide. [Screening receipts](screening.json.gz) · [512 pumped circuit](validation/native-512.json) · [1024 pumped circuit](validation/native-1024.json)

For a nearly unity-gain 1024 port, the two-guide output splits 38.5 dB nominal gain into **21.56 dB and 16.94 dB** on the selected band. It uses 10 mm matrix guides, a 7.0 mm first amplifier and a 2.8 mm second amplifier. The simulated circuit has 1,042 nonlinear guides and 374 mm² of occupied sites. Mean local gain was +0.49 dB for the first matrix and +0.12 dB for the second. The weakest of the sixteen vector–stage combinations reached −0.058 dB. The corresponding 512 circuit used 518 guides and 183 mm². Both settings can be loaded directly as design files. These two-stage results establish the measured gain range on the test panel. Longer cascades would need an error and saturation budget. [1024 two-guide output](validation/split-gain-1024.json) · [512 two-guide output](validation/split-gain-512.json) · [Previous 1024 settings on the same inputs](validation/original-1024.json)

**Positive gain at both stages.** The same two-guide circuit can give the second matrix a fixed 1 dB increase in weight-pump drive. This pays for gain at the second optical stage and leaves the requested mathematical matrices and reference fields intact. Each size was tested on two panels, each with two independent dense matrices and eight vectors. The drive settings were fixed before testing the second panel. The field errors below cover both panels. The gain column takes the worst vector and stage across both.

| Matrix | Mean fJ/complex MAC across two stages | Stage 1 / stage 2, fJ/complex MAC | Field error after one / two MVMs | Weakest local gain |
|---|---:|---:|---:|---:|
| 512 × 512 | **8.79** | 8.30–8.31 / 9.27 | 21.5–21.8% / 35.0–35.2% | **+0.097 dB** |
| 1024 × 1024 | **9.40–9.41** | 8.78–8.80 / 10.02 | 20.1% / 33.6–33.9% | **+0.213 dB** |

The extra drive increases second-stage field error as the amplifier saturates. At 1024, accepting −0.058 dB on the weakest vector brings the average energy back to 8.78 fJ and the two-stage error to 29.3% on the matched panel. [512 matched panel](validation/stage-trim-paired-512.json) · [512 independent panel](validation/stage-trim-independent-512.json) · [1024 matched panel](validation/stage-trim-paired-1024.json) · [1024 independent panel](validation/stage-trim-independent-1024.json)

## Isolation and operation across two stages

With **every weight set to zero**, a perfect multiplier would emit zero for every input. With the 512 input and output amplifiers on, the simulated output field norm was **112%, 44% and 14% of the incident norm** at 20, 30 and 40 dB isolation, respectively. With the output shifted into the neighboring band, it was **0.71%** at 20 dB. This control turns off stochastic noise and measures driven leakage at a fixed 0.25 dB added insertion. It explains why extinction matters even with perfectly programmed weight teeth, and why relative error can be large for a row whose true answer is near zero. [Zero-matrix measurements](isolation.json) · [Isolation experiment](isolation.py)

Leaked input reaches the same row filter and amplifier as the desired dot product. A matched three-vector 512 screening run gave **78.7%** field RMS at 20 dB effective polarization extinction and **21.2%** at 40 dB, with 0.5 dB added insertion in both cases. The lower-energy settings above assume **40 dB extinction and 0.25 dB additional insertion per guide handoff** across 3.048 THz. The model fixes the leakage phase per physical guide across packets and varies it between guides. Gan et al. demonstrated more than 20 dB extinction with less than 0.5 dB loss over 110 nm in a thin-film lithium niobate splitter-rotator. A silicon splitter demonstrated about 42 dB near its center wavelength. The simultaneous broadband extinction, low insertion, material loss and output gain used here remain device targets. [Gan et al., lithium niobate measurement](https://doi.org/10.1364/OL.470216) · [Silicon high-extinction splitter](https://opg.optica.org/ol/abstract.cfm?uri=ol-42-21-4450) · [Nonlinear material and amplifier assumptions](../method.md#physical-evidence)

For two ordinary consecutive matrix operations $A$ and $B$, program the first multiplier with $A$ and the second with $\overline B$ at the software interface. The first stores physical weights proportional to $\overline A$, the second to $B$. Their optical cascade gives

$$
T_{\overline B}(T_A(x))=B\,\overline{\overline{Ax}}=BAx.
$$

The first field can enter the next circuit directly. Supplying the unmodified matrix $B$ to the second conjugating multiplier would instead yield $\overline B A x$. An intervening nonlinear layer must also accept the conjugated field or transform consistently under conjugation. Both native-grid multipliers keep the outside port identical after every MVM. [All-entry, frequency-mixing and two-stage checks](basis.json)

If a pair of stages can share a different internal link, the first can send its output to a neighboring band 4.296 THz higher and the second can return to the original frequencies. This separates the surviving input from the desired output spectrally. With 20 dB mode extinction and 0.20 dB additional insertion, the pair gave **6.56 fJ** at 512 (23.7% / 32.7% field error) and **6.02 fJ** at 1024 (21.8% / 30.3%). These are per-MVM energy estimates. Only the second output has the original absolute carrier grid. [512 alternating-band replay](validation/alternate-band-512.json) · [1024 alternating-band replay](validation/alternate-band-1024.json)

## Running the multiplier

From the parent directory, supply a complex matrix and one vector or a batch of vectors. For 512 coordinates use the corresponding 512 settings. The NPZ contains the measured complex coordinates, native combs, complete time-domain fields and the output carrier offset in GHz.

~~~sh
python -B system_run.py --design-file conjugate-output/design-1024.json \
  --matrix A.npy --input x.npy --fields output.npz --out receipt.json \
  --simulation '{"full_period":true,"nodes":16,"iterations":5}'
~~~

The `--conjugate-output` switch also selects this operation when constructing a custom design. Set `output_sections=0` and `output_db=0` to simulate a passive output. Adding `--matrix B_conjugated.npy` sends the actual output waveform through the second matrix. The ideal basis and frequency checks cover both quadratures of every coefficient, both sizes, a folded schedule and a chirped phase reference. A separate supplied-array run decoded the saved finite-band waveforms and checked the two-stage result against $BAx$. [Basis check script](check.py) · [Supplied-array verification](supplied-arrays.json) · [System entry point](../system_run.py)

For the positive-gain 1024 cascade, choose `conjugate-output/validation/split-gain-1024.json` as the design file, supply both matrices and pass `--simulation '{"stage_mask_trim_db":[3.0,4.0],"full_period":true,"nodes":16,"iterations":5}'`. The corresponding 512 receipt works the same way. Each drive is fixed for all vectors sent to that stage. The numerical reference matrices and target optical brightness stay the same, and the energy meter charges the increased pump drive.
