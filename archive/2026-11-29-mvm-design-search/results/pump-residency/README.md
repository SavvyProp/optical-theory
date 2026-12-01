# Pump energy for repeated MLP calls in a TTT network

**With 17 reads of each frozen weight program, the width-48 grouped SFG estimate falls from 187.19 to 43.14 fJ per useful real MAC** when a usable pump returns after one 0.8 dB trip. Two distinct width-48 matrices perform 34 MVMs across those passes. Their modeled pump and signal-restoration energy is **3.38 nJ for 78,336 useful MACs**, compared with **14.66 nJ** with fresh pumps. This counts local forward arithmetic. A complete visible-token budget would also include the other maps, activations, adjoints, writes, timing and electronics. [Repeated-call ledger](mlp-energy.json)

## What can be reused

The archived deliberation example makes 16 extra thought steps and one visible step. Each frozen FFN or projection uses the same compiled program on 17 sets of input activations. Each physical bank needs its own initial fill, including separate layer, head and core copies. The archived adaptive path predicts from the old weights, uses the old adjoint, writes an update and queries the updated weights on separate readers. The adaptive column below prices the old and updated forward reads. Changing a weight version forces a new fill of the changed program. An independently stored FWM reference has the same waveform across those updates. A design preserving some factor pulses across a write can represent each unchanged pulse as its own bank. [Archived TTT timing and port assignments](../../archive/2026-11-25-mvm/notes/scattering_multipliers.md#single-sequence-throughput-in-the-archived-ttt-architecture) · [Original source bundle, including the thought-step schedule](../../archive/2026-11-25-mvm/archive/sources.tar.xz)

| Width-48 forward MVM | Fresh pump on every read | Frozen MLP over 17 passes | Adaptive forward reads over 17 updates |
|---|---:|---:|---:|
| One-loop SFG | 596.15 | 135.15 | 596.15 |
| Three-loop SFG | 187.19 | 43.14 | 187.19 |
| Serial Hankel FWM, balanced factors | 224.94 | 71.65 | 148.29 |

All columns give partial electrical fJ/MAC. The comparison uses 60,000 native photons per unit, 4× reference conversion for SFG, a 20 dB SFG output amplifier and the original matched fresh-pump rails. The repeated-read sensitivity assumes 99% usable in-mode power after each interaction, one complete return per revisit and 25% wall efficiency for both launch and refill. Fixed bias and additional storage-control power default to zero. The FWM sensitivity applies the assumed retention separately to programmed weights and fixed reference pulses. Its actual residual fields remain unverified. [Energy assumptions and per-bank charges](mlp-energy.json)

## Energy and timing

For a pulse of in-guide energy $E$, let $s$ be its surviving power fraction in the required complex optical mode immediately after a read. Let $T$ be passive transmission per complete return and $g$ the number of returns before that slot is needed again. The reusable optical energy is $E s T^g$ at the next equal-energy read. For $B$ identical reads, initial efficiency $\eta_0$ and refill efficiency $\eta_r$, the ideal-refill pump rail per read is

$$
\frac{E}{B\eta_0}+\frac{B-1}{B}\frac{E(1-sT^g)}{\eta_r}.
$$

The calculator evaluates each event separately for unequal gaps, energy levels, evictions and version changes. It includes a finite cold start, discards the residual after the last use, and can reload if storage and refill cost more than a new launch. Other supplied electrical rails are charged on every call. The denominator sums the useful MACs of the individual MVMs. The generic event interface accepts different paths per bank, holding costs per trip, programming costs per cold load and a refill overhead. [Event calculator](../../models/resident_pump_energy.py) · [TTT workload mapping](../../models/ttt_pump_workload.py)

The one-return example requires storage synchronized to the *same physical slot's* revisit time. The later archived single-sequence pipeline estimates 4.36 µs per arithmetic model pass. A 1 ns store would circulate approximately 4,360 times over that interval. At 0.8 dB per trip the least expensive choice is a fresh pump, returning grouped SFG to **187.19 fJ/MAC**. A longer synchronized delay, a different sequence schedule, or actively maintained storage requires its own loss, fidelity and power budget. The earlier 0.8 dB figure was a short-loop design assumption. [Long-revisit calculation](long-revisit.json) · [Archived short-loop design](../../design/pump-reuse.md)

## Optical field check

We propagated the full returned pump waveform through 17 consecutive uses of each of two dense width-48 matrices on six independent input streams. On the first read, **99.87%** and **99.92%** of pump energy remained in the original programmed mode before return loss. With a 0.8 dB return and noiseless scalar restoration of each pulse, cold fill plus subsequent optical top-ups consumed **21.82% and 21.78%** of the respective fresh-pump totals. The scalar gain preserves data-dependent in-band waveform changes. At call 17 the two-stage output differed from the fresh-pump control by **1.31% RMS**. Absolute two-stage error against the intended matrix product was still **46.03%**, versus **45.97%** for fresh pumps. Passive return alone reached **95.00%** error. Practical refill noise, gain saturation, return phase drift and timing remain open. [Repeated optical propagation](grouped-return.json) · [Waveform simulator](../../models/grouped_pump_return.py)

Reproduce the calls below with the project's NumPy/SciPy environment. New grouped architecture rounds include the repeated MLP ledger alongside their fresh-width comparison in `scaling.json`.

```sh
python models/mvm_scaling_comparison.py --widths 48 64 --mlp-passes 17 --resident-only
python models/mvm_scaling_comparison.py --widths 48 64 --mlp-passes 17 --pump-return-trips 4360 --resident-only
python models/grouped_pump_return.py --calls 17 --return-db 0.8
```
