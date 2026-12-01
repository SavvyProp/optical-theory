"""Online squared-error fast-weight updates on a calibrated four-guide DFG stage."""

import json
from pathlib import Path

import numpy as np

from gradient_write import N, sfg_update, stage_for, write_waveforms


def unit_keys(rng, count):
    keys = rng.normal(size=(count, N))
    return keys / np.linalg.norm(keys, axis=1, keepdims=True)


def replay(seed, tokens, probes, learning_rate, teacher_offset):
    rng = np.random.default_rng(seed)
    initial = rng.normal(size=(N, N)) / np.sqrt(N)
    teacher = initial + teacher_offset * rng.normal(size=initial.shape) / np.sqrt(N)
    keys = unit_keys(rng, tokens)
    queries = unit_keys(rng, probes)
    stage = stage_for(initial)
    digital = initial.copy()

    def read(batch):
        return np.sqrt(stage.gain) * stage.flow(np.atleast_2d(batch), mode=None)

    before_energy = after_energy = digital_before = digital_after = 0.
    for key in keys:
        target = teacher @ key
        before = target - read(key)[0]
        # The write uses the signed, in-phase residual of the current model.
        stage.fields += learning_rate * write_waveforms(stage, sfg_update(before.real, key))
        after = target - read(key)[0]
        before_energy += np.linalg.norm(before) ** 2
        after_energy += np.linalg.norm(after) ** 2

        exact_error = target - digital @ key
        digital_before += np.linalg.norm(exact_error) ** 2
        digital += learning_rate * np.outer(exact_error, key)
        digital_after += np.linalg.norm(target - digital @ key) ** 2

    frozen_prediction = queries @ initial.T
    digital_prediction = queries @ digital.T
    optical_prediction = read(queries)
    truth = queries @ teacher.T
    frozen_difference = np.linalg.norm(frozen_prediction - truth)
    return dict(
        seed=seed,
        same_key_post_over_pre_rms=float(np.sqrt(after_energy / before_energy)),
        digital_same_key_post_over_pre_rms=float(np.sqrt(digital_after / digital_before)),
        heldout_optical_over_frozen_rms=float(np.linalg.norm(optical_prediction - truth) / frozen_difference),
        heldout_digital_over_frozen_rms=float(np.linalg.norm(digital_prediction - truth) / frozen_difference),
        heldout_prediction_change_relative_error=float(
            np.linalg.norm(optical_prediction - digital_prediction) /
            np.linalg.norm(digital_prediction - frozen_prediction)),
    )


if __name__ == "__main__":
    settings = dict(tokens=32, probes=64, learning_rate=.5, teacher_offset=.3)
    results = dict(
        scope="Synthetic online squared-error learner with one token per update. Unit-norm random "
              "keys and independent held-out queries. Teacher is the initial matrix plus an independent "
              "Gaussian perturbation. Each optical write uses its own signed residual. Complex field "
              "errors use all quadratures. Calibrated undepleted finite-window reads, exact coherent "
              "writes, perfect weight retention and fixed linear output gain. Excludes read noise, fiber "
              "drift and loss, SFG writer imperfections, amplifier saturation and energy. This test "
              "does not run a language-model checkpoint or its normalization and minibatch rule.",
        matrix_width=N, branches=4, orders_per_branch=16, settings=settings,
        rows=[replay(seed, **settings) for seed in (1189, 1531)],
    )
    Path(__file__).with_name("ttt-replay.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n")
