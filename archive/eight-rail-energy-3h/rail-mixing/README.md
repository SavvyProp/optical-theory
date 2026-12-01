# Distributing a bright output across the internal amplifier rails

Two passive eight-rail Walsh–Hadamard networks can preserve the existing optical encoding at both external ports. The first distributes the input among the internal amplifiers, and the second undoes that mixing after the row amplifiers. The programmed matrix is $(H\otimes I)W(H^T\otimes I)$. The new networks each use three stages of four balanced 2 × 2 couplers with fixed phases. Both operate across the full native 24 GHz, 132-tooth comb on each spatial rail. They add 24 couplers across the array and two optical paths with individual excess loss. Any phase-control power or mismatch of the fabricated couplers is additional.

The replay charges 0.30 dB per complete mixer, compensates the deterministic insertion in the compiled weights, and injects vacuum into the corresponding loss ports. This is a flat-band transmission target for the assembled circuit. The random matrices, comb brightness and 1.0 mm guide are those used in the early lower-loss package study. For comparison, a fabricated individual broadband adiabatic coupler operated across the telecom bands with less than 0.25 dB excess loss. Measuring the whole eight-rail transfer across the comb would be necessary. [Experimental coupler](https://pmc.ncbi.nlm.nih.gov/articles/PMC12717931/) · [Full waveform replay](replay_mixed.py)

| Input and matrix panel | Optical networks | fJ/MAC | Stage 1 / combined 2-stage field error | Stage 1 / stage 2 minimum local gain |
|---|---|---:|---:|---:|
| Independent dense | [Baseline](../run/raw/00113-semantic.json) | 75.7 | 15.6% / 23.0% | +0.22 / −0.18 dB |
| Same dense | [Two spatial mixers](dense.json) | 80.7 | 15.7% / 22.6% | +0.18 / −0.07 dB |
| Norm-preserving matrices concentrating into one external rail | [Baseline](../run/raw/00114-semantic.json) | 93.9 | 28.7% / 46.4% | −2.98 / −2.37 dB |
| Same external-rail concentration | [Two spatial mixers](focus.json) | 101.6 | 18.2% / 27.0% | −0.12 / +0.16 dB |
| Norm-preserving matrices concentrating into one internal rail after mixing | [Two spatial mixers](hidden-focus.json) | 101.6 | 32.8% / 48.6% | −3.45 / −1.84 dB |

The focused example uses complementary Householder maps. Stage one sends a signed vector into one rail and stage two restores the initial vector. For an internally focused question the first map instead targets the inverse Hadamard image of one rail. The network therefore protects a specified class of external signals while remaining vulnerable to other legitimate inputs and matrices. It has no universal worst-case energy or precision advantage. All rows include the separate-return RF pulse schedule and accept prepared optical inputs. For the older baseline JSON, apply the [schedule reconciliation](../pricing_bridge.py) to reproduce the table.
