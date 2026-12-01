# Four laps through eight SFG guides using signed real weights

One input comb circulates through eight sum-frequency generation (SFG) guides four times. Each guide takes a new pump packet on every encounter and produces four complete 128-term row sums. This gives **32 guide traversals, 512 useful MACs per traversal and 2.048 TMAC/s per installed guide** at one 128 × 128 vector per ns. At the proposed component targets, the isolated system uses **9.39 fJ/MAC** and gives **9.12% pooled calibrated field RMS**. The same system costs **14.43 fJ/MAC at the archived single-output conversion slope**. [Runnable ring model](../models/interleaved_ring.py)

## Frequency plan and optical path

Both data ports use 128 signed field amplitudes on the same 50 GHz grid near 1540 nm, with the same fixed spectral phases, field scale and 80 ps envelope. Label frequency offsets in units of 12.5 GHz. Input tooth `c` occupies bin `4c`. For local row `r = 0,1,2,3`, select idler `508+r`. Program pump tooth `4(127−c)+r` with that row's signed coefficient. The four rows occupy distinct residues modulo four, so the 512 pump teeth independently encode 512 real weights. A fixed phase mask on the pump cancels the data's fixed phase mask at each selected output. Only a signed amplitude varies with each new coefficient. Pump teeth span 6.3875 THz near 860 nm. The four idlers span 37.5 GHz near 551 nm. The 80 ps rectangular envelope is one Fourier period on the fine grid. Filtering and signed coherent readout have to work at that duration.

Launch a single data packet into the ring. At each section inject the weights for the next four rows, extract the entire generated band, reject the spent pump, and send the surviving data to the next section. Each group of four signed receivers sends completed rows to analog storage. After four laps, discard the residual data and use the 128 held results to drive one new comb on the original grid. No column partial sums or splitting of the input are required. Every vector can have a fresh matrix. The pump source then supplies 16.384 trillion independent real coefficients per second across eight sites. Fixed matrices may replay their 32 pump programs. The electrical ledger charges fresh light on every encounter in both cases.

## Timing, parts and storage

An example ring takes 3.25 ns round trip. A fresh input enters every 1 ns. Successive laps of one input arrive 0, 250, 500 and 750 ps into their respective frames. At each station these slots belong to different vectors in steady state. An 80 ps symbol leaves 170 ps until the next arrival. Four complete laps take 13 ns, so the switch can eject a spent packet when its replacement enters. Thirteen vectors can be in flight. Actual guide lengths, propagation delays and settling must fit this schedule.

The system uses eight nonlinear guides with eight pump injection and extraction sites, eight four-frequency idler selectors, 32 balanced receiver channels, a broadband data return with a switched entrance, and 128 output field settings with a comb multiplexer. If the stations are equally spaced in flight time, results arrive 3.25/8 ns apart for the same vector. A dedicated sample bank for each row must cover up to 12.59 ns of skew. Sampling one new value per row per ns takes **872 hold slots** in this allocation, including one for each last-arriving row. The electrical allowance for sampling, holding and switching must also pay for the bandwidth and leakage of that buffer. The section count alone understates the hardware.

## Energy, accuracy and limits

| Isolated system, ordinary loss 0.2 dB per section | Electrical fJ/MAC |
|---|---:|
| Reference conversion slope, extra 0.2 dB per return | 14.43 |
| 3× reference at 80 ps, extra 0.2 dB per return | **9.39** |
| 3× reference at 80 ps, extra 0.6 dB per return | 10.07 |
| 3× reference at 80 ps, extra 1.0 dB per return | 10.85 |
| Illustrative 20 ps reference diluted as 1/duration to 80 ps, extra 0.2 dB per return | 26.29 |

The reference is 0.1% matched photon conversion at 125 fJ of shaped pump energy in a single-output experiment. The ring's energy-only crossover is **2.53× that slope in its actual 80 ps pulse**. If a guide produced the reference at 20 ps and otherwise simply followed inverse-duration scaling, the 3× operating point at 80 ps would need 12× its extrapolated useful conversion per joule. Four-row flat complex response over the data and pump bands, with sufficient mode collection and low loss, still requires measurement. [Measured single-output SFG projection](https://journals.aps.org/prresearch/supplemental/10.1103/PhysRevResearch.6.L022040/Frequency_bin_unitaries_supplement.pdf) · [Multi-output mode-sorting experiment](https://doi.org/10.1103/PRXQuantum.4.020306)

At the 3× point the electrical rails in fJ/MAC are 3.456 for the fresh pump, 1.728 for the regenerated carrier, 0.171 for the local oscillator, 1.711 for receivers, output drivers and shared controls, 2.197 for initial data generation and its drivers, and 0.122 for the additional routing and storage allowance of 2 pJ/vector. The total is **153.78 pJ/vector**, leaving 10.06 pJ/vector for any further costs, equivalent to 0.61 fJ/coefficient with a fresh matrix. The ledger assumes 25% wall-to-shaped-pump efficiency before 0.2 dB of injection loss, 40% carrier-source efficiency, 80% output transmission and 80% idler collection. Returning a data packet three times incurs the extra return loss three times. At nominal loss its final interaction sees 6.8 dB of accumulated passive attenuation. Later pump packets carry more power to compensate. [Shared source and receiver model](multirow-energy.md)

Varying one parameter at a time, the 10 fJ/MAC energy limit occurs at **0.563 dB of extra loss per return**, **0.237 dB of ordinary loss per section**, or **21.1% wall-to-shaped-pump efficiency** before injection. The nominal ordinary loss assumption is already 0.2 dB. These limits come from rebalancing launch and pump powers and do not certify field accuracy on the boundary.

The field simulation propagates all three waves with depletion, then applies balanced shot noise, reset and receiver noise, 2% RMS writer error and ±3 clipping. It assumes flat phase matching, no walk-off or residual dispersion, ideal four-mode selection and coherent pump timing. Two independent dense programs set four fixed analog gains, one for each lap, of 1.019, 1.040, 1.076 and 1.139. On six different matrices and 48 held-out input vectors the nominal gain gave **11.24%** pooled error. Applying the fixed gains to the noisy receiver estimates gave **9.12%**, or 8.98–9.44% by matrix. An all-positive aligned row demands 11.31 and clips at 3. A cancelling alternating input gave 0.00283 absolute deterministic RMS. A first measurement should use all four rows with unrelated weights and record the complex idler and residual-data fields after each lap, including an edge-of-band perturbation and a signed null. That measures whether calibration transfers across pump programs and whether return loss, dispersion and hold noise fit the budget.

```sh
OPENBLAS_NUM_THREADS=1 python3 models/interleaved_ring.py --propagate
```
