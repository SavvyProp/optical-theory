# Eight-rail forward-energy search evidence

The [operating-point comparison](../2026-12-01-before-half-rail/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/forward-energy/README.md) describes the 0.75 mm 1024 × 1024 design. The scripts here use the full optical propagation, Fourier coefficient compiler, RF model and row OPA in the [research snapshot](../2026-11-29-mvm-design-search/README.md). Run them from the top of the optical-theory repository in a NumPy/SciPy environment. Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` when running several cases concurrently.

The [passive replay](replay.py) accepts RF length and grouping, row amplifier length and gain, signed-comb brightness in photons per unit, pump-mask trim in dB, resident feedback amplitude coefficient, and a matrix/device seed. Its optional `--partial-vacuum` switch seeds the partial-result mode and its return losses. Each output includes cold and replenishment matrix-pump energies in electrical pJ and the row and RF contributions for the same run. The array inherits an old common-return area field in its raw output; use the separate-return site ledger for footprint.

The [SOA replay](soa_replay.py) applies gain and insertion loss to the 65 recirculations, adds independent spontaneous emission per visit, and applies packet-dependent gain compression. It charges the bias on each populated site. Its `--wigner` switch uses symmetric noise ordering for both native modes and the local active/loss channels. This is a different noise sensitivity from adding only missing partial-return fluctuations to the original passive model. Compare active and passive runs in the same convention when attributing an improvement to an SOA.

The 81.65 fJ/MAC candidate uses `--rf 3 --row-mm 5 --group 2 --gain 45 --mask-db 0.36 --bright 360000 --seed 1243919 --calls 10 --partial-vacuum` with the passive replay. The brighter short-row passive candidate uses `--row-mm 4.5 --mask-db 0.50 --bright 550000 --rf 3 --group 2 --gain 45 --partial-vacuum`. The higher-gain 4 mm row candidate uses `--row-mm 4 --mask-db 0.65 --bright 1300000 --rf 4 --group 2 --gain 49 --partial-vacuum`. Their raw records include the matrix/device seeds and probe counts.

The two-stage errors, energy and minimum sampled gains are calculated on the native full optical waveform. The gain statistic is per stage relative to its actual optical input. The second error compares the emitted field to the ideal composition of both matrices. One fixed pump-mask trim for each configuration applies to all test vectors and both independently programmed matrices.

The [sweep table](results/sweep.csv) records the screening, holdout, and stress configurations. The two stage energy columns include SOA bias at the listed operating point. Field RMS is a fraction, gain is in dB, and the numbers of probes and independent matrices are different quantities. Files named in the table's raw column are relative to [results](results/). In the SOA raw files, use `total_fj_including_bias` for the charged cost. The `fj_mac` field in those files covers optical pumps and RF.

To reproduce the 3 mm signal-only comparison from the repository root, run the following twice, first for passive returns and then for signal-loop SOAs. Set `--sg` to 0 or 0.12 and use a different output path for each.

```sh
python archive/eight-rail-forward-energy/soa_replay.py --rf 3 --grp 2 --opalen 6.5 \
  --outgain 45 --bright 550000 --mask 0.72 --seed 1403321 --calls 4 \
  --sg 0.12 --ig 0 --insertion 1 --esp 5 --nsp 2.5 --bias 32.7 --wigner \
  --out /tmp/eight-rail-signal-only.json
```

For the passive 12-vector sensitivity with exposed matrix-pump fills and top-ups, run

```sh
python archive/eight-rail-forward-energy/replay.py --rf 3 --group 2 --row-mm 6.5 \
  --gain 45 --bright 550000 --mask-db 0.72 --seed 1403321 --calls 12 \
  --partial-vacuum --out /tmp/eight-rail-passive.json
```

A uniform `--extra 0.05` adds 0.05 dB to both native returns and their final release. `--challenge focus` replaces the two random matrices with norm-preserving Householder transformations that concentrate a vector onto one rail, then redistribute it. Use the outer `options` on the resident-pump replays or `params` on the SOA replays for the full settings. The earlier geometry screens store the complete solver options under `result.options`.
