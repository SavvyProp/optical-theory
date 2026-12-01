# Native gain with locked stored weights

The separate-selector study evaluated 42 active placements or gain settings on the two common dense matrix stages. 0 met the sampled limits simultaneously. The limits are 16% single-stage RMS, 24% cumulative two-stage RMS, and at least −0.10 dB minimum local gain at each stage. Each screening record has three independent input vectors, two 1024 × 1024 real matrix programs, and three-point Gauss propagation. The shared selectors retain forward-read, backward and write port access in the layout. The numerical tests cover the read direction. [Complete energy, area and error comparison](comparison.csv)

## Passive controls and selected active programs

For each physical route, selection first minimizes the largest threshold violation and then stage-mean energy. A 1 pJ accessible saturation scale and the full set up to the favorable 5 pJ assumption are considered. Coincident selections appear once. The stored-mask calibration uses the original sample. Optical input and row gain, mask adjustment and native SOA gain can differ among the selected settings. [Selection and held-out configurations](qualify_gain.py)

| Circuit and raw record | fJ/MAC | RMS, stage 1 / through stage 2 | Minimum local stage gains, dB | Meets all sample criteria |
|---|---:|---:|---:|---:|
| [low-passive](records/low-passive.json) | 173.43 | 15.11% / 23.19% | +0.28 / +0.07 | yes |
| [passive-identity](records/passive-identity.json) | 173.43 | 14.92% / 22.73% | +0.28 / +0.04 | yes |
| [place-passive](records/place-passive.json) | 837.68 | 23.88% / 37.50% | +0.94 / +0.39 | no |
| [low-1pj · low-signal-front4](records/low-signal-front4.json) | 259.54 | 18.15% / 25.80% | +0.53 / +0.00 | no |
| [place-1pj · place-signal-front9.5](records/place-signal-front9.5.json) | 819.53 | 24.40% / 35.02% | +0.61 / -0.19 | no |
| [place-all · place-signal-5pj-net30](records/place-signal-5pj-net30.json) | 566.62 | 20.97% / 30.85% | +0.51 / -0.05 | no |

The six-node, four-vector passive control reproduced all ten compared measurements of the independent production replay exactly. The primary run used the same measured return-loss inputs. The separate-selector PLACE route costs 0.286/0.422 dB per native signal/partial lap outside the guide. The integrated target costs 0.227/0.253 dB. The four-port variant removes the additional partial selector and changes the reference. A positive result on one route needs a matched replay before transfer to another. [Identity verifier](passive_identity.py) · [Independent production record](../run/raw/00138-semantic.json) · [Physical routes](../native-layout.md)

## Independent programs and input stresses

Each held-out dense measurement redraws both matrix programs and the input vectors. The same predetermined physical drive settings and calibration procedure apply to both arrays. Mask trim can be adjusted once from the original screening gain. The held-out tests use the recorded value. The first held-out seed uses six Gauss nodes and four vectors. The second uses three nodes and three vectors. The concentrated-input stress uses two vectors. Device stress raises SOA interface loss, internal spontaneous emission and phase sensitivity. [Locked test definitions](qualify_gain.py)

| Circuit and raw record | fJ/MAC | RMS, stage 1 / through stage 2 | Minimum local stage gains, dB | Meets all sample criteria |
|---|---:|---:|---:|---:|
| [qual-low-1pj-hold](records/qual-low-1pj-hold.json) | 263.81 | 19.29% / 26.31% | +0.64 / +0.05 | no |
| [qual-place-1pj-hold](records/qual-place-1pj-hold.json) | 870.23 | 27.20% / 37.88% | +0.86 / -0.07 | no |
| [qual-place-all-hold](records/qual-place-all-hold.json) | 583.65 | 22.52% / 31.92% | +0.70 / +0.03 | no |

The serialized run completed 4 planned qualification or optional tap cases. 8 cases reached the numerical deadline before launch. [Completion record](qualification-plan.json)

## Precision interpretation

The samples measure whole-complex-field relative RMS over the physical time window. Stage 2 receives stage 1’s noisy output. Stage-local minimum gain measures coherent projection on the requested field. A positive projection alone can coexist with substantial incoherent error. This qualification establishes a tested set of inputs and matrix draws. Probability of failure over arbitrary operating conditions, device yield, and optical weight-update accuracy require separate evidence. [Optical model](../REPLAY.md)

## Conditional 10% interferometric signal-arm tap

Each tap uses two 0.10 dB couplers, 0.025 dB bypass loss, an additional 1 mW/site for phase trim and control, 1 dB total gain-arm access, 0.25 dB distributed internal loss and a linewidth enhancement factor of 2. Each site reserves another 0.25 mm² for couplers, phase control, termination and routing, and 2.35 mm equivalent flight including the active paths. The 32.7 mW bias and 1 pJ saturation are the same as the direct-arm model. The full orthogonal output is terminated, with power saved in the raw meter. The replay assumes matched optical group delay and a frequency-independent 10% tap. Wang et al. measured broadband 10:90 power division. The assumed 0.10 dB excess per coupler, control budget and phase-matched 128-site layout remain fabrication targets. [Tap circuit and noise transfer](tap_soa.py) · [Tap coupler measurements](https://doi.org/10.1364/OL.542474)

| Layout | fJ/MAC | RMS, one / two stages | Min. stage gains, dB | Packed area | SOA gross gain, dB | Coherent dark-port fraction |
|---|---:|---:|---:|---:|---:|---:|
| [low-tap-2vec](tap-controls/low-tap-2vec.json) | 138.93 | 20.1% / 29.0% | +0.33 / -0.02 | 1412.0 mm² | 4.29 | 1.58% |

An analytic group-delay check for the optional 10% coherent SOA tap gives a material tolerance for its two arms. At the 1.572 THz comb edge, an untracked relative delay of 5 fs changes accumulated phase over 65 weak-signal returns by 0.45–0.48 rad. A 25 fs error adds about 2.1 dB of edge attenuation and 2.2–2.4 rad of phase. Varying both physical ratios from 10% to 8% or 12% gives approximately 5–6 dB of accumulated transfer change on the two test settings. Fixed errors could be included in mask calibration if enough modulation range and pump power remain. Long-term stability and loaded transfer have to be verified independently. [Group-delay and tap-ratio tolerances](tap-tolerances.json) · [Reproduction](tap_tolerances.py)
