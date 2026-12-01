# Numerical reproduction and model boundary

Run from the repository root with Python 3, NumPy, SciPy, Matplotlib, a C compiler and one BLAS thread. The system solver builds a temporary shared library from the repository’s original three-wave RK4 source. The main held-out parameters are frozen in the JSON files next to this document. Running a qualification under a different output name preserves the original trial records.

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python -B results/monarch-8x8-1h/system/capacity.py
python -B results/monarch-8x8-1h/system/qualify.py --file calibrated-star --out reproduced-calibrated-star --seeds 271843,632419,918157
python -B results/monarch-8x8-1h/system/baseline.py
```

The first qualifier uses three independent pairs of row-normalized real Gaussian matrices, 96 independent uniform unit-RMS input vectors per stream, and two Monte Carlo streams. The two-stage calculation hands over the complete optical waveform inside the native packet. All 64 complex projections and energy elsewhere in the accepted packet contribute to field RMS. The native-grid diagnostic retains just the 64 projections. Gain is reported as the minimum clean complex projection versus the desired field, together with row-level and local stage diagnostics. Each subsequent layer uses its own matrix, pump and SOA state.

The physical integrator propagates high pump, signal and idler envelopes using photon-normalized three-wave equations. It keeps broadband sidebands through the laps, includes finite aperture and group delay, and uses a calibrated first-order inverse for the weight program. A centered split-step propagation test implements the assumed material walk-off. Higher-order material dispersion, optical carrier phase-lock electronics, thermal drift outside the specified distribution, continuous off-slot amplifier bias/ASE and a fabricated package transfer remain open. The accepted native temporal window is gated. A separate clearing sensitivity and an eight-stage replay retained a residual from the previous input. [Core propagation](crt.py) · [Finite envelope and SOA](packet.py) · [Causal router ports](wrappers.py) · [Return and eight-stage check](chains.py)

With 96 reads the model charges the first coherent fill at the storage coupler, then the calibrated top-up against the actual depleted residual of the previous read. The two Monte Carlo streams give independent realizations of that clock. The pump-time program repeats at the vector issue period. With one read, the pump bypasses the storage coupler and pays the full wall-to-delivered energy on every launch. Both workloads start at prepared optical data and mask ports. Separate 25% pump delivery and 12.1% incremental native amplifier efficiencies are used. Each fJ/MAC is an electrical core energy divided by 4,096 useful real MACs.

The exploration proceeds from the weak screen (`frontier.py`) to the finite-packet search (`campaign.py` with the named panel configurations), distributed propagation, robust gain search, partial sorting, then independent validation. The journal lists the successive architecture changes. Timed optimizers accept an ISO-8601 UTC end time through `--until`. Their large JSONL traces are supporting search evidence and can be compressed losslessly by the finalization script after the requested hour. The holdout comparison uses the frozen qualification runs and the physical baseline. [Summary generator](report_metrics.py) · [Search journal](../campaign.md)
