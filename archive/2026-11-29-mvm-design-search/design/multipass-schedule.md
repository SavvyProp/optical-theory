# Reusing two data loops for a dense 128 × 128 MVM

**Eight nonlinear sections can serve all 32 encounters at one billion vectors/s in a scheduled four-lap design.** Split each 128-tooth input between two rings. Each ring owns 64 output rows and contains four sum-frequency generation (SFG) sections. At each section inject a fresh, independently shaped two-quadrature weight comb, mix it with the passing data, extract the entire generated band and measure four signed row results. Only the remaining data continues to the next section or lap. After 16 interactions per data copy, write the collected 128 signed results onto a fresh comb with the input's 50 GHz spacing, phase convention, 40 ps field window and brightness. The estimated complete cost is **9.715 fJ/MAC at 8× the reference conversion slope**, and **22.855 fJ/MAC at the reference**. [Four-row encoding and straight-bank alternative](quadrature-tiles.md) · [Timing and loss model](../models/multipass_schedule.py)

Each encounter uses 128 input teeth at 50 GHz and 258 complex pump teeth at 25 GHz over 6.425 THz. The four selected idlers are 25 GHz apart. Two selected in-phase projections and two quadrature projections encode 512 independent real coefficients. Both operands interact in the guide. The local oscillator serves the receiver. None of the 32 pump pulses per vector is reused. Each section needs one timed pump injection, pump rejection, residual-data routing, a matched four-idler selection path and four balanced receivers. A downstream analog demultiplexer assigns the four signed results to their native comb addresses.

## Timing and support parts

| Quantity | Eight guides | Four guides | Two guides |
|---|---:|---:|---:|
| Nonlinear sections per ring × laps per copy | 4 × 4 | 2 × 8 | 1 × 16 |
| Native vector rate / frame | 1 Gvector/s / 1 ns | 0.5 Gvector/s / 2 ns | 0.25 Gvector/s / 4 ns |
| Proposed round trip through sections, switch and return | 1.25 ns | 0.75 ns | 0.75 ns |
| Time until circulating data is dumped | 5 ns | 6 ns | 12 ns |
| Physical balanced receivers / native output field settings | 32 / 128 | 16 / 128 | 8 / 128 |
| In-flight vectors / sufficient analog result slots | 5 / 640 | 3 / 384 | 3 / 384 |
| Guide encounters per completed vector, both rings | 32 | 32 | 32 |
| Useful MACs per encounter / sustained TMAC/s per guide | 512 / 2.048 | 512 / 2.048 | 512 / 2.048 |

The eight-guide loop has 40 ps packets and one 250 ps slot at each section, leaving 210 ps between illuminated windows. New input vectors enter together at the two 2 × 2 switches every 1 ns. The first vector arrives at the entrance section at 0, 1.25, 2.50 and 3.75 ns. Modulo 1 ns those are the four distinct slots. It returns to the switch at 5 ns, where the next fresh input replaces it and the spent packet goes to a dump. Other packets pass through the same switch in its circulate state. This accomplishes injection and ejection with one active two-port exchange per ring and avoids a passive recombination loss between independent inputs. Each switch changes state twice per vector. Its settled optical amplitude and phase over the data band are what matter. A thin-film lithium-niobate switch experiment reported 0.15 dB MZI insertion loss and rise/fall times of 160/120 ps. The complete broadband return, nonlinear sections and pump interfaces in this layout still need characterization. [Zheng et al., Phys. Rev. Research](https://doi.org/10.1103/PhysRevResearch.5.033206)

The shorter rings also keep 250 ps slots. In units of one slot the respective loop lengths are 5, 3 and 3, each coprime with its number of laps. Every lap therefore visits a different slot within its input frame. The model checks the simultaneous steady-state schedule and coverage of all 128 rows. A fixed flight-time offset to a particular section leaves its slot separations unchanged. The quoted round trips are design assumptions. For example, four 35 mm guides at an assumed group index of 2.2 alone use about 1.03 ns of the eight-guide system's 1.25 ns round trip. Delay, switch, couplers and group-velocity dispersion across the band must fit the rest, or the round trip and live storage must be redesigned. The archived projection used a 35 mm guide. Its measured conversion spectrum does not establish the required broad response. [Archived experiment](https://journals.aps.org/prresearch/supplemental/10.1103/PhysRevResearch.6.L022040/Frequency_bin_unitaries_supplement.pdf)

The eight-guide design needs up to five vector contexts across its two rings. Five 128-cell analog result banks suffice if results can be read into the writer before that context's next use. A separate output latch accommodates any extra writer settling. Each balanced channel samples at 4 Gsample/s. The slower two designs still need 4 Gsample/s per physical receiver. Each guide receives four billion 258-tooth pump packets per second. Delivering a different matrix every 1 ns means 16.384 trillion independently supplied real coefficients/s across the eight guides. Repeated matrices may use periodic programs. The power model charges fresh shaped light every visit. Additional electrical coefficient acquisition or changing a weight shaper each slot must fit the residual margin.

## Compounded loss and the energy crossover

For encounter index `j = 0,…,15` in either ring, `S` sections per ring, 0.2 dB data loss per ordinary section-to-section transition and `L` dB extra per completed loop, the passive data power at entry relative to the first pass is

```text
D[j] = 10^(−(0.2 j + L floor(j/S))/10).
```

The pump energy for the same weak product grows as `1/D[j]`. The simulation also propagates the actual depleted data field to the next encounter. It does not amplify or reset the circulating data. In the eight-guide case the last useful encounter follows 15 ordinary transitions and three feedback crossings. With an additional 0.2 dB per return, passive data power there is 3.6 dB below the first pass. Light discarded after finishing has no effect on an earlier row.

The isolated ledger charges both comb carriers, optical weights, a 3 dB loss for packing independently supplied real rows into I/Q, LO, signed readout, control, analog drive and regeneration. The assumptions include 25% wall-to-shaped-row efficiency before I/Q packing, 0.2 dB extra entry loss on both the data and pump routes, 80% idler collection, ±3 field range, a 7.5% receiver noise allocation, and 5 mW shared control power. The additional **2 pJ/vector** is an assumed total allocation for the switch drivers, addressing the multi-vector analog holds, faster clocking and any increment over the base per-row readout/drive charges. The switch measurement above establishes a component timing and optical loss comparison. It does not price these electronics.

| Isolated electrical fJ/MAC, 0.2 dB extra per feedback crossing | Eight guides | Four guides | Two guides |
|---|---:|---:|---:|
| At 1× reference slope in the actual 40 ps mode | 22.855 | 24.280 | 27.408 |
| At the same 8× slope in all three systems | **9.715** | 10.421 | 11.930 |
| At 8× with extra return loss raised to 0.6 dB | 10.354 | 12.145 | 17.023 |
| Minimum slope multiple to reach 10 fJ/MAC | 7.406× | 8.961× | 13.363× |
| Separately tested slope | 8× | 10× | 14× |
| Electrical fJ/MAC at separately tested slope | **9.715** | **9.615** | **9.848** |
| At that slope, largest extra return loss for 10 fJ/MAC | 0.385 dB | 0.311 dB | 0.221 dB |

The 1× anchor is an archived single-output projection assumption of 0.1% matched conversion for 125 fJ in-guide pump light. No measurement in these studies supports 8× at 40 ps for 258 complex pump addresses and bright data fields. If a guide obtained the reference slope at 20 ps and its useful conversion per pump joule scales inversely with pulse duration, the resulting slope at 40 ps would be 0.5×. An 8× target would then require 16× that extrapolated efficiency. [Conversion reference and timing assumptions](multirow-energy.md)

At 8× the eight-guide system spends 159.18 pJ per 128² MVM. In fJ/MAC the shaped pump costs 3.616, output light 1.808, LO 0.181, baseline receiver/drive/control 1.711, initial comb/drive 2.277 and incremental electronics 0.122. At the assumed optical losses, **6.66 pJ/vector** is the total ceiling on incremental electronics. After reserving the 2 pJ allocation, the remaining margin is **4.66 pJ/vector** or **0.285 fJ per independently rewritten coefficient** if all weights are rewritten. Actual buffering, shaper losses and routing electronics can exceed this allowance.

## Receiving a natively complex weight comb

If the producer directly supplies a phase-registered complex pump, allocate 25% wall-to-shaped-light efficiency before the same 0.2 dB entry loss. This removes the external 3 dB quadrature packing cost. This assumption requires a measurement of actual optical weight preparation, including shaping loss. Re-optimizing the data, pump and reference brightness changes both depletion and accuracy. The following are independent field simulations at the resulting operating points. The same two-beam interaction, receivers, return paths, electronics allowance and external comb ports are used.

| Native complex pump, 8× useful slope at 40 ps | Eight guides | Four guides | Two guides |
|---|---:|---:|---:|
| Gvector/s | 1 | 0.5 | 0.25 |
| Isolated fJ/MAC at 0.2 dB extra return loss | **7.59** | **8.18** | **9.43** |
| Same system at 1× reference slope, fJ/MAC | 16.92 | 18.02 | 20.41 |
| Fixed-gain calibrated field RMS at 8× | 9.58% | 9.70% | 9.92% |
| Range over six held-out matrices | 9.23–9.81% | 9.37–9.93% | 9.65–10.14% |
| Calibrated RMS with 1° common LO offset | 9.76% | 9.84% | 10.10% |
| Extra return loss where energy reaches 10 fJ/MAC | 1.87 dB | 0.76 dB | 0.28 dB |

The eight-guide case delivers one MVM for 124.39 pJ. The corresponding straight bank spends 121.06 pJ and uses sixteen nonlinear sections and 64 balanced receivers. Closing the two data loops therefore halves both counts at an estimated price of 3.33 pJ/vector. Across both rings the eight-guide scheme still needs 32 signed receivers, 128 output field settings and storage for five vectors. A fresh matrix every vector requires 16.384 trillion real coefficient values per second. After the listed electrical rails, the eight-guide operating point leaves 39.45 pJ/vector for additional costs, or 2.41 fJ per coefficient if the entire remainder goes to fresh upstream writes. [Straight-bank operating point](quadrature-tiles.md)

With native complex weights the eight-guide energy crossover at nominal loss is **3.70×**. A separately simulated **4×** point gives **9.72 fJ/MAC and 8.85% calibrated field RMS** (8.38–9.14% across the six matrices). At the reference slope it costs 16.92 fJ/MAC. For the experiment, measure the selected signed field transfer for each of four independent, equal-norm rows with all four illuminated. Record total delivered pump energy as well as the fraction assigned to each row. The model's slope uses that row's assigned in-guide pump energy, and its electrical budget charges the sum over all four.

## Signed-output check

The test propagates the full pump and data fields through all 16 encounters in a data copy with fresh pumps and empty idlers each time. It includes the nonuniform loop transmission, estimated photon budget, off-target conversion, finite-reference balanced readout, receiver noise, fixed 2% output setting error and clipping. It uses one gain fitted on a separate matrix for all subsequent rows. Each evaluation uses six held-out dense matrices, eight vectors per matrix and 48 readout draws per output. Flat phase matching, matched 40 ps rectangular windows, ideal output selection, and dispersionless, phase-stable return paths remain assumptions. Optical switch transients, interpacket leakage and analog-hold drift during residence are unmeasured. [Shared accuracy test](../models/quadrature_tiles.py) · [Three-wave propagation](../models/coded_multirow.py)

| Regenerated field RMS | Eight guides, 8× | Four guides, 10× | Two guides, 14× |
|---|---:|---:|---:|
| Nominal receiver gain | 10.08% | 10.63% | 11.75% |
| Fixed calibrated gain | **8.83%** | **9.06%** | **9.64%** |
| Calibrated with 1° / 3° common LO error | 9.01% / 10.25% | 9.24% / 10.43% | 9.82% / 10.95% |

All three clip a legal aligned output of 11.31 to 3. The result is an ensemble error estimate for approximate inference. To discriminate the eight-guide design from the simpler straight bank, first return a broad 128-tooth data packet through one switched loop four times. Measure per-tooth loss, phase and leakage with adjacent slots occupied. Repeat with pump and data at operating brightness and integrate the switch, hold and readout rails over complete frames. At the stated 8× slope a feedback penalty above 0.385 dB exhausts the energy margin even under the assumed 2 pJ/vector electronics allocation.

```sh
OPENBLAS_NUM_THREADS=1 python3 models/multipass_schedule.py --native-pump --propagate 8
OPENBLAS_NUM_THREADS=1 python3 models/multipass_schedule.py --native-pump --slope 4 --propagate 8
OPENBLAS_NUM_THREADS=1 python3 models/multipass_schedule.py --native-pump --propagate 4
OPENBLAS_NUM_THREADS=1 python3 models/multipass_schedule.py --native-pump --propagate 2
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 models/multipass_schedule.py --propagate 8
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 models/multipass_schedule.py --slope 10 --propagate 4
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 python3 models/multipass_schedule.py --slope 14 --propagate 2
```
