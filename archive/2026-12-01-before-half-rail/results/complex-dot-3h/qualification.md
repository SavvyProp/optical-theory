# Independent physical replays

Each linked receipt contains the programmed settings, test seed, every stage and per-vector errors. The passive design has a passive input and one shared output guide. The shared design adds one input preamplifier per rail. The three-output-guide design divides the output gain among three guides in series. One call earns one complex MAC for each matrix entry. The tables average the energy of two independently programmed matrices. RMS values compare the actual output to the requested optical field or its decoded coordinates. The second stage receives the entire three-word optical record from the first stage.

| Circuit | Rows at once | Vectors per matrix | fJ / complex MAC | Field RMS, stages 1 / 2 | Coordinate RMS, stages 1 / 2 | Weakest local gain (dB) |
|---|---|---|---|---|---|---|
| [512 passive](validation/passive-input-512.json) | 128 | 12 | 8.26 | 20.5% / 28.4% | 17.9% / 26.5% | -0.29 |
| [1024 passive](validation/passive-input-1024.json) | 128 | 12 | 11.10 | 20.6% / 28.6% | 18.2% / 26.8% | -0.73 |
| [512 shared](validation/long96-512-shared.json) | 128 | 96 | 8.57 | 18.5% / 26.4% | 16.8% / 25.3% | -0.42 |
| [1024 shared](validation/long96-1024-shared.json) | 128 | 96 | 7.10 | 18.4% / 26.0% | 16.5% / 24.7% | -0.40 |
| [512 three output guides](validation/confirm-three-output-512.json) | 128 | 24 | 7.22 | 19.5% / 29.0% | 18.4% / 28.2% | -0.26 |
| [1024 three output guides](validation/confirm-three-output-1024.json) | 128 | 16 | 6.83 | 19.3% / 29.0% | 18.2% / 28.2% | -0.17 |
| [1024 faster single converter](validation/043-fast-1024.json) | 128 | 7 | 6.68 | 18.8% / 27.7% | 16.9% / 26.3% | -0.26 |
| [512 64 rows](validation/038-512-compact.json) | 64 | 7 | 9.91 | 22.9% / 31.6% | 21.3% / 30.5% | -0.43 |
| [1024 64 rows](validation/043b-mid-native-1024.json) | 64 | 6 | 9.42 | 25.2% / 35.5% | 21.4% / 32.7% | -0.16 |
| [512 32 rows](validation/042c-compact-gain-512.json) | 32 | 8 | 17.79 | 24.0% / 33.2% | 21.5% / 31.5% | -0.39 |
| [1024 32 rows](validation/043a-compact-native-1024.json) | 32 | 6 | 16.32 | 25.7% / 35.8% | 22.2% / 33.3% | -0.32 |
| [512 higher precision](validation/044-split-input-gain-512.json) | 128 | 8 | 9.59 | 16.1% / 22.7% | 14.1% / 21.4% | -0.32 |
| [1024 higher precision](validation/045-split-input-gain-1024.json) | 128 | 8 | 6.45 | 17.7% / 24.7% | 15.7% / 23.3% | -0.40 |
| [1024 per-rail output](validation/long96-1024-primary.json) | 128 | 96 | 8.60 | 22.6% / 30.8% | 19.4% / 28.5% | -0.10 |
| [1024 tighter gain margin](validation/014-precision1024.json) | 128 | 6 | 23.40 | 17.9% / 24.4% | 13.8% / 21.5% | -0.03 |

## Parts, operating rate and area

The nonlinear-guide count includes the DFG matrix guides and all pumped gain or output guides. Each weight loop can contain several independently programmed time slots. The dense estimate counts occupied sites in a packed array. The wider component allocation gives dedicated area to each part. The external facet column gives the area of a square die with one 127 µm-pitch row of optical ports on each edge. Off-chip fibers are external to all three site estimates. The issue interval is the distance between admitted independent vectors in a full pipeline.

| Circuit | Teeth / pitch (GHz) | Nonlinear guides | Weight loops | Dense sites (mm²) | Wider sites (mm²) | Square facet floor (mm²) | Issue (ns) | Complex TMAC/s | Complex TMAC/s/mm² at dense pitch |
|---|---|---|---|---|---|---|---|---|---|
| [512 passive](validation/passive-input-512.json) | 128 / 24 | 513 | 512 | 148.0 | 2,055 | 1,078 | 0.667 | 393.2 | 2.66 |
| [1024 passive](validation/passive-input-1024.json) | 128 / 24 | 1025 | 1024 | 267.3 | 3,997 | 4,303 | 1.333 | 786.4 | 2.94 |
| [512 shared](validation/long96-512-shared.json) | 128 / 24 | 517 | 512 | 160.2 | 2,077 | 1,095 | 0.667 | 393.2 | 2.46 |
| [1024 shared](validation/long96-1024-shared.json) | 128 / 24 | 1033 | 1024 | 291.6 | 4,042 | 4,370 | 1.333 | 786.4 | 2.70 |
| [512 three output guides](validation/confirm-three-output-512.json) | 128 / 24 | 519 | 512 | 166.2 | 2,089 | 1,103 | 0.667 | 393.2 | 2.37 |
| [1024 three output guides](validation/confirm-three-output-1024.json) | 128 / 24 | 1035 | 1024 | 297.7 | 4,055 | 4,386 | 1.333 | 786.4 | 2.64 |
| [1024 faster single converter](validation/043-fast-1024.json) | 128 / 24 | 1033 | 1024 | 285.4 | 4,030 | 4,370 | 1.000 | 1048.6 | 3.67 |
| [512 64 rows](validation/038-512-compact.json) | 128 / 24 | 261 | 256 | 105.9 | 1,165 | 283 | 1.333 | 196.6 | 1.86 |
| [1024 64 rows](validation/043b-mid-native-1024.json) | 128 / 24 | 521 | 512 | 201.2 | 2,189 | 1,128 | 2.000 | 524.3 | 2.61 |
| [512 32 rows](validation/042c-compact-gain-512.json) | 128 / 24 | 136 | 128 | 91.4 | 735 | 79 | 2.000 | 131.1 | 1.43 |
| [1024 32 rows](validation/043a-compact-native-1024.json) | 128 / 24 | 265 | 256 | 128.7 | 1,136 | 301 | 4.000 | 262.1 | 2.04 |
| [512 higher precision](validation/044-split-input-gain-512.json) | 128 / 24 | 521 | 512 | 175.9 | 2,109 | 1,111 | 0.667 | 393.2 | 2.24 |
| [1024 higher precision](validation/045-split-input-gain-1024.json) | 128 / 24 | 1041 | 1024 | 337.7 | 4,137 | 4,437 | 1.333 | 786.4 | 2.33 |
| [1024 per-rail output](validation/long96-1024-primary.json) | 128 / 24 | 1040 | 1024 | 344.6 | 4,500 | 4,429 | 1.333 | 786.4 | 2.28 |
| [1024 tighter gain margin](validation/014-precision1024.json) | 128 / 24 | 1040 | 1024 | 323.2 | 4,585 | 4,429 | 1.333 | 786.4 | 2.43 |

Multiply the complex TMAC/s by eight for a real-operation-equivalent TOPS convention. For identical 6.708 ns vector intervals the 512 and 1024 multipliers provide 39.1 and 156.3 complex TMAC/s, respectively, when their optical schedules fit. The CSV also reports coefficients per occupied mm² and power at each maximum issue rate. [All sampled points](performance.csv) · [Size and density under area budgets](area-budgets.csv)

## Pump and RF energy

The first four numerical columns give fJ per complex MAC at 96 reads per matrix. The remaining columns change the number of independent vectors sharing the initial pump fill. The steady value comes from the measured-model fixed replenishment. Prepared input light, upstream source efficiency and delivery, writing electronics, phase-lock control, cooling and packaging are outside this boundary.

| Circuit | Matrix pumps | Input gain | Output conversion | RF | Fresh matrix | 8 uses | 96 uses | Steady refill |
|---|---|---|---|---|---|---|---|---|
| [512 passive](validation/passive-input-512.json) | 6.45 | 0.00 | 1.50 | 0.31 | 37.2 | 11.6 | 8.26 | 7.96 |
| [1024 passive](validation/passive-input-1024.json) | 10.15 | 0.00 | 0.75 | 0.19 | 51.7 | 15.8 | 11.10 | 10.67 |
| [512 shared](validation/long96-512-shared.json) | 5.05 | 1.65 | 1.57 | 0.31 | 36.3 | 11.8 | 8.57 | 8.28 |
| [1024 shared](validation/long96-1024-shared.json) | 4.30 | 1.76 | 0.85 | 0.19 | 31.1 | 9.9 | 7.10 | 6.85 |
| [512 three output guides](validation/confirm-three-output-512.json) | 2.69 | 1.99 | 2.22 | 0.31 | 29.3 | 9.8 | 7.22 | 6.99 |
| [1024 three output guides](validation/confirm-three-output-1024.json) | 4.53 | 1.00 | 1.11 | 0.19 | 29.9 | 9.5 | 6.83 | 6.59 |

## Pump operating points

The output-gain column gives the nominal total small-signal gain and the number of cascaded guides used to supply it. The local gain reported above includes the complete loaded matrix, routing and output conversion. Peak powers are per individual guide, over the recorded test. Weight drift is the largest relative field displacement of a matrix pump from its programmed pulse.

| Circuit | Matrix guide (mm) | Rows per input copy | Input gain (dB) | Output dB / guides | Peak W, matrix / input / output | Weight drift |
|---|---|---|---|---|---|---|
| [512 passive](validation/passive-input-512.json) | 8.5 | 8 | 0 | 42 / 1 | 0.93 / 0.00 / 5.81 | 0.09% |
| [1024 passive](validation/passive-input-1024.json) | 8.5 | 8 | 0 | 42 / 1 | 1.57 / 0.00 / 5.94 | 0.06% |
| [512 shared](validation/long96-512-shared.json) | 8.5 | 8 | 7 | 37 / 1 | 0.93 / 7.46 / 6.31 | 0.32% |
| [1024 shared](validation/long96-1024-shared.json) | 8.5 | 8 | 8 | 39 / 1 | 0.74 / 15.35 / 6.81 | 0.33% |
| [512 three output guides](validation/confirm-three-output-512.json) | 8.5 | 8 | 8 | 39 / 3 | 0.56 / 8.25 / 6.94 | 0.39% |
| [1024 three output guides](validation/confirm-three-output-1024.json) | 8.5 | 8 | 8 | 39 / 3 | 0.87 / 9.07 / 6.87 | 0.27% |

The 50 and 100 mm² targets are reporting objectives. The area-budget CSV selects dense, 128-tooth, 24 GHz points with at most 25% one-stage field RMS and a weakest sampled transfer of at least −0.5 dB. The energy-at-precision comparison also imposes a two-stage error bound and gives results for −0.5 dB, −0.1 dB and nonnegative minimum transfer. [Minimum energy at matched precision and guide counts](energy-at-precision.csv) · [Physical assumptions and evidence](method.md) · [Energy and area calculations](report.py)
