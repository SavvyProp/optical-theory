# From signed-real tiles to the direct complex row multiplier

This snapshot preserves the former top-level `design/` and `results/` directories, the previous project overview and the then-current optimizer entry. The two moved directories contained 1,209 files. The diagrams, trial databases, code and individual physical receipts remain together at their original relative paths inside this snapshot. [Previous project overview](previous-overview.md) · [Active half-rail design](../../half-rail/README.md)

## Which evidence applies to which circuit?

| Question | Finding and entry point |
|---|---|
| How did the signed-real rail tile read and write? | Input and partial-result fields had separate paths, and the high-band residual returned to external weight memory. An SFG update needed the saved input and error on distinct native modes. The four component sheets describe the Fourier/Hankel hardware. [Array and cell](results/tile-scaling-1k-2k/eight-rail-split/README.md) · [Pump memory](design/eight-rail-training/weight-memory.svg) · [Training evidence](results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/README.md) |
| Why did the energy estimate change? | The final signed-real reports priced delivered pump energy, the finite three-wave response, RF pulse trains and calibrated gain. Under the 1.08 dB return scenario RF alone was 27.25 fJ/real MAC. Charging upstream light generation is a separate boundary. [Energy ledger](results/tile-scaling-1k-2k/eight-rail-split/training-evaluation/energy-optimization/README.md) |
| How is arbitrary complex Ax implemented? | The matrix guide produces a conjugated dot. Selecting the conjugating sideband in the shared output stage restores ordinary Ax. The original 512 and 1024 searches included compact row schedules, output-gain splits, mode-paired pumps and different material losses. Some apparently smaller real designs exploit dependent quadratures. [Method](results/complex-dot-3h/method.md) · [Independent replays](results/complex-dot-3h/qualification.md) · [Search decisions](results/complex-dot-3h/decisions.md) |
| What changes for conjugated output? | Program the conjugated weights at the sum frequencies and generate each row on its destination tooth. Input and partial fields need strong same-frequency polarization isolation. The ordinary Ax control used less energy at matched gain on that panel. The full-rail dual-gain benchmark is 8.78 fJ/complex MAC, 20.1% single-stage field error, 1,042 nonlinear guides and 373.99 mm² of packed sites. [Former schematic and comparisons](results/complex-dot-3h/conjugate-output/README.md) · [Benchmark receipt](results/complex-dot-3h/conjugate-output/validation/split-gain-1024.json) |
| Why distinguish rail scheduling from output ownership? | The alternative with eight locally owned output banks assigns sixteen row paths to each bank and keeps 128 row paths total. The retained half-rail schedule has only 64 total, handles two 64-tooth packets per output rail, and takes 16 steps. [Output-bank check](results/complex-dot-3h/conjugate-output/rail_banks.py) · [Active schedule](../../half-rail/README.md) |

A previous reservoir-packing study paired two weight streams on orthogonal polarizations and metered insertion, finite extinction and differential phase. Sharing one fiber can reduce fiber count while increasing pump refill. Independent spatial modes add another calibration and crosstalk problem. The current 512-channel bank takes no credit for either option. [Pump-pair model](results/complex-dot-3h/pump_pair.py) · [Paired 1024 control](results/complex-dot-3h/validation/050-fiber-pair-1024.json)

## Reproduce a previous result

The dense solver includes finite-word propagation, returned pump fields, optical noise, input replay, output routing and calibration. Each JSON in `validation/` stores its design, simulation settings, seed, stage measurements and geometry. The broad campaign includes the compressed guide trial database and amplifier trials. The small-signal screen, ideal basis checks and full two-stage receipts answer different questions. [Search index](results/complex-dot-3h/README.md) · [Raw evidence inventory](results/complex-dot-3h/raw-archive.json)

From this snapshot run the command below to replay the full-rail control. The relative `archive/` entries let the solver import the original dispersion and RF models without duplicating earlier campaigns.

~~~sh
cd results/complex-dot-3h
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B system_run.py \
  --design-file conjugate-output/validation/split-gain-1024.json \
  --simulation '{"seed":831735,"calls":8,"stages":2,"nodes":16,"iterations":5,"workers":4,"chunksize":8,"full_period":true}' \
  --out /tmp/full-rail-control.json
~~~

For a user-supplied matrix or error vector the same entry point accepts `--matrix A.npy --input x.npy --fields output.npz`. The [active training model](../../half-rail/gradient.md) specifies the operation and the transposed program needed for a gradient read.
