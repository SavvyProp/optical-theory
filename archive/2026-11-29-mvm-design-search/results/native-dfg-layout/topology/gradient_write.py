"""Check a phased SFG rank-one write against the static-input direct DFG read model."""

import json
import math
from pathlib import Path

import numpy as np

from static_input import StaticInput, N
from optimize import masks
from study import LIB


def stage_for(target):
    # Same optics and gate-loss credit as the static-input positive-gain panel.
    lap_loss = .2 - (.03 - 10 * math.log10(1 - 1e-4) - .012)
    return StaticInput(target, B=4, db=29., br=180000, sl=.032, period=1200,
                       up=8, loss=1.08, u=.80, iters=8, steps=4,
                       output_db=1., isolation_db=40., bleed_phase=.1,
                       return_jitter=.01, lap_extra_db=lap_loss,
                       facet_isolation_db=40., facet_drift=.03)


def operator(stage):
    # The calibration operator measures every native column at fixed linear gain.
    return stage.flow(np.eye(N), mode=None).T * math.sqrt(stage.gain)


def relative_error(actual, target):
    return float(np.linalg.norm(actual - target) / np.linalg.norm(target))


def physical_masks(target):
    orders = np.arange(N)[:, None]
    teeth = np.arange(2 * N - 1)
    return masks(target) * np.exp(-2j * np.pi * orders * teeth / N)


def sfg_update(error, x):
    # Co-propagating native inputs give every sum tooth q=k+j in one order.
    phase = np.exp(-2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N)
    return np.stack([np.convolve(error * ramp, x) for ramp in phase]) / N


def unseeded_writer_check(error, x, update):
    # Periodic flat-matched guide without a resident pump. Scale both native
    # fields to a weak peak in the dimensionless units of the three-wave solver.
    samples = 8 * N
    peak = .01
    phase = np.exp(-2j * np.pi * np.outer(np.arange(N), np.arange(N)) / N)
    signal = np.tile(np.fft.ifft(x, n=samples) * samples, (N, 1))
    idler = np.fft.ifft(error * phase, n=samples, axis=-1) * samples
    scale_s = peak / np.max(abs(signal))
    scale_i = peak / np.max(abs(idler))
    signal = np.ascontiguousarray(signal * scale_s)
    idler = np.ascontiguousarray(idler * scale_i)
    pump = np.zeros_like(signal)
    LIB.propagate(signal.size, signal, idler, pump, 4)
    generated = np.fft.fft(pump, axis=-1) / (-samples * N * scale_s * scale_i)
    return dict(native_peak_dimensionless=peak,
                generated_127_tooth_relative_error=relative_error(generated[:, :2*N-1], update))


def write_waveforms(stage, update):
    # Optical envelopes in the existing branch order, loss normalization and guard.
    scheduled = update[stage.orders] * stage.coeff[None, :, None]
    periods = np.fft.ifft(scheduled, n=stage.ns, axis=-1) * stage.ns
    for branch in range(stage.B):
        shift = -branch * stage.ns // stage.B
        periods[branch] = np.roll(periods[branch], shift, axis=-1) * math.sqrt(2)
    return np.concatenate((periods, periods[:, :, :stage.ext]), axis=-1)


def trial(seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, N]))
    target = rng.normal(size=(N, N))
    target /= np.linalg.norm(target, axis=1, keepdims=True)
    error, x = rng.normal(size=(2, N))
    error /= np.linalg.norm(error) * np.linalg.norm(x)
    gradient = np.outer(error, x)  # Unit Frobenius norm.
    update = sfg_update(error, x)
    original_masks = physical_masks(target)

    stage = stage_for(target)
    initial = operator(stage)
    old_fields = stage.fields.copy()
    increment = write_waveforms(stage, update)
    stage.set_program(gradient)
    waveform_error = relative_error(increment, stage.fields)

    writes = []
    for step in (.01, .1):
        new_masks = physical_masks(target - step * gradient)
        stage.fields = old_fields - step * increment
        observed = (initial - operator(stage)) / step
        projection = float(np.vdot(gradient, observed).real)  # Gradient has unit norm.
        writes.append(dict(
            requested_update_frobenius_norm=step,
            ideal_postwrite_mask_relative_error=relative_error(original_masks - step * update, new_masks),
            realized_update_relative_error=relative_error(observed, gradient),
            projection_on_requested_update=projection,
            directional_cosine=projection / float(np.linalg.norm(observed)),
        ))

    transposed = operator(stage_for(target.T))
    return dict(seed=seed, forward_basis_relative_error=relative_error(initial, target),
                separately_compiled_transpose_basis_relative_error=relative_error(transposed, target.T),
                ideal_sfg_spectrum_relative_error=relative_error(update, physical_masks(gradient)),
                scheduled_waveform_relative_error=waveform_error,
                idealized_unseeded_threewave_check=unseeded_writer_check(error, x, update),
                writes=writes)


if __name__ == "__main__":
    result = dict(
        scope="Ideal SFG convolution and exact coherent increment on calibrated stored fields. "
              "A separate weak, unseeded three-wave check uses periodic packets, flat phase "
              "matching and zero propagation loss. "
              "Readback uses the deterministic undepleted finite-window DFG compiler operator "
              "at fixed linear gain. Excludes pulse routing, measured writer transfer, fiber coupling and drift, "
              "pump depletion on readback, amplifier saturation, amplifier noise and energy.",
        matrix_width=N, branches=4, orders_per_branch=16, sum_teeth=2 * N - 1,
        rows=[trial(seed) for seed in (101, 36117)],
    )
    destination = Path(__file__).with_name("gradient-write.json")
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
