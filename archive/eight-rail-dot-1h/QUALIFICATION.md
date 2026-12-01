# Selected full optical replays

Energy is fJ per useful real MAC at the supplied-pump boundary. RMS covers the complex emitted field, including guard light, after the indicated number of dense matrices. The lowest local coherent gain covers all reported input vectors at both stages. The photon setting is 500,000 per unit coordinate unless indicated. Each record includes the exact hardware choices and per-vector measurements.

## Comparisons on the archived dense matrices

| Circuit | Vectors | fJ/MAC | One-stage RMS | Two-stage RMS | Min gain | Record |
|---|---:|---:|---:|---:|---:|---|
| 9 mm, low routing loss | 8 | 8.97 | 14.75% | 19.76% | -0.079 dB | [Fields and meters](qualification/301-matched-low.json) |
| Fully spatial 9 mm array, low routing loss | 8 | 7.28 | 14.74% | 19.74% | -0.081 dB | [Fields and meters](qualification/951-fully-spatial-matched.json) |
| Same 9 mm circuit, component routing loss | 8 | 14.19 | 14.71% | 19.67% | -0.087 dB | [Fields and meters](qualification/302-matched-component.json) |
| Shorter shutter and amplifier guard | 6 | 9.52 | 11.39% | 17.14% | -0.107 dB | [Fields and meters](qualification/701-short-gate-precision.json) |
| Balanced two-stage output, eight matched vectors | 8 | 9.06 | 15.20% | 20.56% | -0.064 dB | [Fields and meters](qualification/801-split-matched.json) |
| 20 dB and 20.5 dB output amplifiers | 4 | 9.06 | 15.10% | 20.48% | +0.064 dB | [Fields and meters](qualification/601b-measured-gain-pair.json) |
| 18 dB and 22.5 dB output amplifiers | 4 | 8.92 | 14.27% | 19.11% | -0.027 dB | [Fields and meters](qualification/601c-split-18-22.json) |
| Two-word collecting aperture | 4 | 7.61 | 14.66% | 20.08% | -0.028 dB | [Fields and meters](qualification/303-two-word.json) |
| 2.125-word collecting aperture | 4 | 8.33 | 14.58% | 19.90% | -0.029 dB | [Fields and meters](qualification/304-seventeen-eighths.json) |
| 1.875-word collecting aperture | 4 | 7.25 | 15.75% | 21.60% | -0.038 dB | [Fields and meters](qualification/305-fifteen-eighths.json) |

## Independent dense matrices and alternative components

| Circuit | Vectors | fJ/MAC | One-stage RMS | Two-stage RMS | Min gain | Record |
|---|---:|---:|---:|---:|---:|---|
| Shorter shutter, independent check | 8 | 9.52 | 11.59% | 17.03% | -0.131 dB | [Fields and meters](qualification/702-independent-precision.json) |
| Matched 9 mm design, independent check | 6 | 8.97 | 14.46% | 18.91% | -0.152 dB | [Fields and meters](qualification/703-independent-standard.json) |
| 10.25 mm, two-word aperture, component-loss validation | 6 | 9.06 | 16.49% | 22.36% | -0.054 dB | [Fields and meters](qualification/961-component-two-word-frozen.json) |
| Balanced two-stage output, independent check | 5 | 9.07 | 14.38% | 19.98% | +0.023 dB | [Fields and meters](qualification/802-split-independent.json) |
| Two-word collecting aperture, independent check | 6 | 7.61 | 14.54% | 19.63% | -0.031 dB | [Fields and meters](qualification/901-two-word-independent.json) |
| Shorter input amplifier, independent check | 4 | 8.78 | 14.99% | 19.77% | +0.014 dB | [Fields and meters](qualification/902-shorter-input-independent.json) |
| 10 mm, component routing loss | 3 | 12.33 | 14.73% | 20.22% | -0.087 dB | [Fields and meters](qualification/401-area-component-longer.json) |
| 9.5 mm, component losses, 750k photons per unit | 3 | 10.69 | 15.44% | 21.54% | -0.136 dB | [Fields and meters](qualification/402-bright-component.json) |
| Two serial input amplifiers, component losses | 3 | 10.58 | 15.90% | 23.88% | -0.467 dB | [Fields and meters](qualification/403-split-front.json) |
| 10.25 mm, two-word aperture, component routing | 3 | 8.85 | 15.31% | 21.39% | -0.123 dB | [Fields and meters](qualification/405-midterm.json) |
| Higher propagation loss, component routing | 3 | 19.49 | 14.73% | 20.29% | -0.106 dB | [Fields and meters](qualification/406-material-mid.json) |
| 21 dB and 20.5 dB output amplifiers | 4 | 8.62 | 15.10% | 22.08% | +0.021 dB | [Fields and meters](qualification/601d-21-plus-20.json) |
| Output rail mixer and differential delays | 4 | 9.65 | 18.61% | 26.12% | -0.418 dB | [Fields and meters](qualification/502-dense-walsh.json) |
| Two outputs per DFG guide | 3 | 34.32 | 17.77% | 28.68% | -0.028 dB | [Fields and meters](qualification/207-multidot-control.json) |

## Return, reuse and dynamic range controls

| Circuit | Vectors | fJ/MAC | One-stage RMS | Two-stage RMS | Min gain | Record |
|---|---:|---:|---:|---:|---:|---|
| Calibrated response-fit control, 96 weight reads | 5 | 8.43 | 17.96% | 26.64% | -0.105 dB | [Fields and meters](qualification/201-folded-low.json) |
| 4.5 dB external matrix return | 3 | 11.49 | 18.27% | 27.54% | -0.067 dB | [Fields and meters](qualification/204-surface-folded.json) |
| One cold weight fill per vector | 3 | 27.57 | 18.27% | 27.54% | -0.067 dB | [Fields and meters](qualification/206-fresh-weights.json) |
| Fixed optical refill, finite return bandwidth | 4 | 8.47 | 18.11% | 26.44% | -0.112 dB | [Fields and meters](qualification/210-fixed-96.json) |
| Output concentrated onto one rail | 4 | 8.33 | 33.11% | 45.05% | -3.799 dB | [Fields and meters](qualification/205-focus-folded.json) |
| Output concentrated onto one coordinate | 4 | 8.32 | 88.55% | 89.57% | -19.672 dB | [Fields and meters](qualification/211-single-coordinate.json) |
| Concentrated rail with static output mixer | 3 | 9.51 | 19.42% | 38.66% | -3.936 dB | [Fields and meters](qualification/501-focus-walsh.json) |
| Concentrated coordinate with static mixer | 3 | 9.51 | 76.37% | 91.41% | -11.920 dB | [Fields and meters](qualification/503-coordinate-walsh.json) |
| Input amplifier removed | 3 | 27.41 | 19.49% | 25.90% | -0.463 dB | [Fields and meters](qualification/603-no-front-control.json) |

## Search coverage

The weak-field search returned 214,264 evaluations across 144,292 distinct parameter settings. The sum of recorded intervals containing work was 3,601.0 seconds. Timestamp gaps over eight seconds were excluded. 59 full circuit replays produced both emitted optical fields. The full-system table keeps controls, tuning seeds and frozen validation records identifiable. [Timing audit](summary.json) · [All completed circuit replays](systems.csv) · [Agent proposal history](run/semantic-log.jsonl)
