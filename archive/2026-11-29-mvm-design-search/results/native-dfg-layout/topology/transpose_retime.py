"""Test a fixed optical mask-slot permutation for a transpose read on the direct DFG stage."""

import copy
import json
import math
from pathlib import Path

import numpy as np

from gradient_write import N, operator, relative_error, sfg_update, stage_for, write_waveforms
from handoff import amplify, select
from study import calibration_gain, energy
from ttt_replay import unit_keys


def retime(stage, fields):
    """Shift complete periods in the shared phase reference and rebuild their guard."""
    locations = {int(m): (b, t) for b, group in enumerate(stage.orders) for t, m in enumerate(group)}
    result = np.empty_like(fields)
    for m, (dest, visit) in locations.items():
        source, old_visit = locations[-m % N]
        period = fields[source, old_visit, :stage.ns]
        # Positive roll delays a packet. StaticInput advances each branch by b*T/4.
        shift = m * stage.up + (source - dest) * stage.ns // stage.B
        scale = stage.coeff[visit] / stage.coeff[old_visit]
        period = np.roll(period, shift) * scale
        result[dest, visit] = np.concatenate((period, period[:stage.ext]))
    return result


def packet_errors(stage, amplifier, inputs, targets, seed):
    vacuum_rng = np.random.default_rng(seed + 9811)
    amplifier_rng = np.random.default_rng(seed + 459)
    native_error, other_band, target_energy = 0., 0., 0.
    for batch, target in zip(inputs, targets):
        stage.flow(batch, 'load', vacuum_rng)
        signal, noise, _ = amplify(stage.wave, amplifier, amplifier_rng)
        received, _ = select(signal + noise, 4.)
        spectrum = np.fft.fft(received, axis=-1) / stage.ns
        native_error += energy(spectrum[:, :N] - target)
        other_band += energy(spectrum[:, N:])
        target_energy += energy(target)
    return dict(native_relative_rms=math.sqrt(native_error / target_energy),
                full_packet_relative_rms=math.sqrt((native_error + other_band) / target_energy))


def alternating_reads(forward, independent, w, seed):
    """Tap a launch-ready forward mask, route one backward read, discard its residual."""
    forward.store.clear()
    retimed = copy.deepcopy(forward)
    calibration = np.random.default_rng(seed + 321)
    limit = math.sqrt(3)
    batches = calibration.uniform(-limit, limit, (4, 1, N))
    samples = np.array([forward.flow(x, 'load') for x in batches])
    bias, _, make_amplifier = calibration_gain(
        N, forward.gain, forward.br, 30., 30., .35, 3.01, samples, batches @ w.T, .03)
    forward.store.clear()
    arms = (retimed, independent)
    amps = [make_amplifier(bias + .42) for arm in arms]
    vacuum = [np.random.default_rng(seed + 5000) for arm in arms]
    ase = [np.random.default_rng(seed + 2000) for arm in arms]
    forward_noise = np.random.default_rng(seed + 9811)
    inputs = np.random.default_rng(seed + 8117)
    scores = np.zeros((len(arms), 3))
    for _ in range(32):
        x, g = inputs.uniform(-limit, limit, (2, 1, N))
        forward.flow(x, 'load', forward_noise)
        for amp, rng in zip(amps, ase):
            amplify(forward.wave, amp, rng)  # Forward slot sets the next SOA state.
        snapshot = forward.fields.copy()
        for (branch, visit), outgoing in forward.store.items():
            # Study.flow uses a local idler phase. Restore the common reference and
            # include the actual residual deviation from the mean used for top-up.
            phase = np.exp(.53j * branch)
            snapshot[branch, visit] += forward.u * forward.ret * phase * (
                outgoing[0] - forward.mean[branch, visit])
        retimed.fields = retime(forward, snapshot)
        target = g @ w
        for index, arm in enumerate(arms):
            arm.store.clear()
            arm.flow(g, 'load', vacuum[index])
            signal, noise, _ = amplify(arm.wave, amps[index], ase[index])
            received, _ = select(signal + noise, 4.)
            spectrum = np.fft.fft(received, axis=-1) / arm.ns
            scores[index] += (energy(target), energy(spectrum[:, :N] - target), energy(spectrum[:, N:]))
    return {label: dict(native_relative_rms=math.sqrt(native / target),
                        full_packet_relative_rms=math.sqrt((native + other) / target))
            for label, (target, native, other) in zip(('retimed_live_bank', 'separately_compiled'), scores)}


def trial(seed, loaded):
    rng = np.random.default_rng(np.random.SeedSequence([seed, N]))
    w = rng.normal(size=(N, N))
    w /= np.linalg.norm(w, axis=1, keepdims=True)
    forward = stage_for(w)
    remapped = copy.deepcopy(forward)
    remapped.fields = retime(forward, forward.fields)
    independent = stage_for(w.T)
    result = dict(seed=seed,
                  remapped_basis_relative_error=relative_error(operator(remapped), w.T),
                  independent_basis_relative_error=relative_error(operator(independent), w.T))

    # Checking the linear encoding identity requires no inversion of the calibrated masks.
    raw = copy.deepcopy(forward)
    raw.set_program(w)
    transformed = retime(raw, raw.fields)
    raw.set_program(w.T)
    result['linear_encoding_identity_error'] = relative_error(transformed, raw.fields)
    if not loaded:
        return result

    train_rng = np.random.default_rng(seed + 722)
    train = train_rng.uniform(-math.sqrt(3), math.sqrt(3), (10, N))
    val = train_rng.uniform(-math.sqrt(3), math.sqrt(3), (4, 3, N))
    forward.flow(train, 'train')
    pre = np.array([forward.flow(v, 'load') for v in val])
    bias, _, make_amplifier = calibration_gain(N, forward.gain, forward.br, 30., 30., .35, 3.01,
                                               pre, val @ w.T, .03)

    # The remapped return simply tops up toward each transformed mask, assuming
    # a unit mean transfer inside the guide. No W.T-specific training is used.
    for b in range(remapped.B):
        for t in range(remapped.H):
            remapped.mean[(b, t)] = remapped.fields[b, t] * np.exp(-1j * .53 * b)
    independent.flow(train, 'train')
    inputs = rng.uniform(-math.sqrt(3), math.sqrt(3), (24, 3, N))
    targets = inputs @ w
    result['loaded'] = {}
    for label, stage in [('retimed', remapped), ('separately_compiled', independent)]:
        # A cold-start read uses unit-RMS dense inputs. No SOA saturation/noise in this metric.
        cold_read = stage.flow(inputs[0], 'load') * math.sqrt(stage.gain)
        stage.store.clear()
        amps = make_amplifier(bias + .42)
        metrics = packet_errors(stage, amps, inputs, targets, seed)
        metrics['cold_dense_relative_error_before_soa_at_fixed_gain'] = relative_error(cold_read, targets[0])
        result['loaded'][label] = metrics
    result['alternating_slots'] = alternating_reads(forward, independent, w, seed)
    return result


def after_weight_writes(seed):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(N, N)) / math.sqrt(N)
    teacher = w + .3 * rng.normal(size=w.shape) / math.sqrt(N)
    stage = stage_for(w)
    digital = w.copy()
    for key in unit_keys(rng, 32):
        target = teacher @ key
        prediction = stage.flow(key[None, :], None)[0].real * math.sqrt(stage.gain)
        stage.fields += .5 * write_waveforms(stage, sfg_update(target - prediction, key))
        digital += .5 * np.outer(target - digital @ key, key)
    forward_signed = operator(stage).real
    stage.fields = retime(stage, stage.fields)
    backward = operator(stage)
    return dict(seed=seed,
                vs_transpose_of_realized_signed_matrix=relative_error(backward, forward_signed.T),
                vs_transpose_of_digital_updated_matrix=relative_error(backward, digital.T))


if __name__ == '__main__':
    seeds = (101, 36117, 9026, 9283, 314, 928)
    report = dict(
        scope='Retiming of calibrated nominal forward optical packets at fixed branch phase reference. '
              'Each branch routes and shifts one 40 ps periodic field, corrects its visit gain, and reconstructs its guard. '
              'The nonlinear forward calibration is performed once per matrix. The separate transpose calibration is a comparison only. '
              'Optical sorter loss, dispersion, guard reconstruction error, phase errors in the new routes, and routing a live post-update field are unpriced.',
        basis='Pooled field error over 64 real basis inputs in the noiseless fixed-pump compiler operator, with fixed linear gain.',
        loaded_scope='One stage, 24 vector periods at three streams, unit-RMS-distribution native inputs, StaticInput 29 dB/180000 photons, '
                     '1.08 dB return. Each backward run fills and locally recirculates the retimed masks; no alternating forward/backward mode changes. Four seeds. Depleted pump and persistent loop, vacuum, phase drift and jitter, saturated SOA, '
                     'ASE and finite filter. Both transpose reads reuse forward SOA bias with the nominal first-stage +0.42 dB trim. '
                     'The retimed top-up uses the nominal returned mask without data-based compensation. Fixed-gain cold control uses the '
                     'first three dense inputs with no noise and no output SOA saturation. No cascaded or hardware-Jacobian claim.',
        alternating_scope='32 alternating forward/error-vector pairs at fixed W, one stream per seed. Tap the restored next launch '
                          'field including the forward read residual and its mean-compensated replenishment. Assume an ideal working copy, '
                          'retention of the parked master, coherent routing, cyclic shifts and regenerated guards. Discard the gradient-read '
                          'pump after each use. Both paths use identical gradient noise draws, finite filter, forward-only calibrated gain '
                          'and SOA state updated on both slots. No optical tap/restore energy or router loss is charged.',
        rows=[trial(seed, index < 4) for index, seed in enumerate(seeds)],
        after_writes_scope='32 sequential synthetic delta-rule writes, each using the signed forward residual. Deterministic '
                           'fixed-pump reads and ideal coherent incremental writing and retention as in ttt_replay. '
                           'Only the initial forward W is calibrated. The final error includes both quadratures.',
        after_writes=[after_weight_writes(seed) for seed in (1189, 1531)],
    )
    Path(__file__).with_name('transpose-retime.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
