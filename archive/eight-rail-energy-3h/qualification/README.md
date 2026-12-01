# Bridge from the preceding energy estimate

These tests reuse the exact settings and random seeds of the original six-vector 0.75 mm preamplified reference and eight-vector 1.50 mm reduced-walkoff holdout. Both use eight input amplifiers, a 96-vector weight lifetime, the same 24 GHz port and 313 TOPS. Entries are fJ per useful real MAC, averaged across two independently programmed stages.

| Reference planes and return assumptions | 0.75 mm, reference dispersion | 1.50 mm, hypothetical reduced walkoff |
|---|---:|---:|
| Old report, 25% source, no separate delivery loss, 1.08 dB return | [36.77](../../eight-rail-energy-followup/results/input-preamp-holdout.json) | [26.48](../../eight-rail-energy-followup/lengths/preamp-margin-holdout.json) |
| Revised optical solver and energy meter, previous switch pulse count, same boundary and paths | [36.77](exact075-legacy.json) | [26.48](exact150-legacy.json) |
| Same optical replay and prior pulse count, 10% electrical-to-optical source and 1.5 dB fresh ingress | [112.75](exact075-legacy.json) | [76.43](exact150-legacy.json) |
| Also replay the 3.30 dB external round trip, retuning weight feedback from 0.84 to 0.70 | [204.72](exact075-fiber.json) | [128.07](exact150-fiber.json) |
| Also charge both physical native switches and their simulated release duration | **210.42** | **133.78** |

These two controls isolate changes in accounting and return conditions. The old 1.50 mm card halves the two group-index mismatches by assumption. It is retained only for this comparison. It is excluded from the material-card optimizer. The inlet and row pump return losses change together with the weight-loop loss in the 3.30 dB case. The separate-return pulse schedule adds 5.71 fJ/MAC for this particular RF length and grouping. The last line is obtained by applying the RF adapter to the corresponding optical trace. Comparing higher- and lower-efficiency electricity sources on the same optical replay is valid. Changes to feedback, loop loss, guide length, dispersion or gain need a new optical replay. [Physical RF pulse schedule](../rf_schedule.py) · [Trace repricing](../pricing_bridge.py) · [Reference planes and evidence](../accounting.md) · [Optical and electrical regression checks](accounting-check.json)
