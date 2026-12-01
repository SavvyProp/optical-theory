"""Replay repeated MVM calls with a resident complex weight-comb pulse per mask.

Each independent stream has its own pump bank for each of two matrices. The
first call uses the same six vectors as grouped_circular_stress. Only the pump
is stored between vectors. Every vector has a fresh data field and empty idler.
"""
import argparse
import json
from math import sqrt

import numpy as np

from grouped_circular_stress import depleted, prepare, propagate
from stored_circular_stress import relative


class PumpBank:
    def __init__(self, width, return_db, restore):
        self.width = width
        self.transmission = 10**(-return_db/10)
        self.restore = restore
        self.pulses = {}
        self.reset_totals()

    def reset_totals(self):
        self.totals = np.zeros(7)

    def __call__(self, slot, data, template, idler, slope, steps):
        incident = np.broadcast_to(template, data.shape)
        nominal_energy = np.sum(abs(template)**2)
        nominal_total = len(data)*nominal_energy
        cold = slot not in self.pulses
        added = nominal_total
        if not cold:
            incident = self.pulses[slot] * sqrt(self.transmission)
            remaining = np.sum(abs(incident)**2, axis=-1, keepdims=True)
            added = 0.
            if self.restore:
                # A noiseless per-packet scalar gain: it preserves relative
                # amplitudes and phases, including any unwanted components.
                added = float(np.maximum(nominal_energy-remaining, 0).sum())
                incident *= np.sqrt(nominal_energy / remaining)
        transmitted, generated = depleted(data, incident, idler, slope, steps)
        # The archived three-wave solver returns the first operand and the
        # idler. Interchanging symmetric lower-frequency operands recovers
        # the exiting pump with the same measured incoming idler.
        exiting, swapped_idler = depleted(incident, data, idler, slope, steps)
        np.testing.assert_allclose(swapped_idler, generated, rtol=1e-10, atol=1e-9)
        # A finite 2T sample window has half-pitch spectral bins. Keep
        # the N programmed integer-pitch modes (even indices), including
        # data-dependent distortions within their N-dimensional span.
        spectrum = np.fft.fft(exiting, axis=-1)
        selected = np.zeros_like(spectrum)
        selected[:, :2*self.width:2] = spectrum[:, :2*self.width:2]
        returned = np.fft.ifft(selected, axis=-1)
        self.pulses[slot] = returned
        projection = np.sum(template.conj()*returned, axis=-1)/nominal_energy
        self.totals += [nominal_total, np.sum(abs(incident)**2), np.sum(abs(exiting)**2),
                        np.sum(abs(returned)**2), nominal_energy*np.sum(abs(projection)**2),
                        np.sum(abs(exiting-template)**2), added]
        return transmitted, generated

    def summary(self):
        target, incident, surviving, accepted, matched, deviation, top_up = self.totals
        return dict(incident_fraction_of_nominal=float(incident/target),
                    total_exit_energy_fraction_of_nominal=float(surviving/target),
                    selected_comb_energy_fraction_of_nominal=float(accepted/target),
                    programmed_mode_energy_fraction_of_nominal=float(matched/target),
                    exit_field_change_rms_relative_to_program=float(sqrt(deviation/target)),
                    optical_energy_to_fill_or_restore_fraction_of_nominal=float(top_up/target))


def run(width=48, branches=3, seed=261126, calls=17, probes=6, return_db=.8, samples_per_tooth=8):
    if min(width, branches, calls, probes, samples_per_tooth) < 1 or width < 2 or branches > width:
        raise ValueError("Use width >= 2, a valid branch count and positive sample/call counts.")
    if not np.isfinite(return_db) or return_db < 0:
        raise ValueError("Choose a nonnegative finite round-trip loss in dB.")
    slope, gain = 4., 100.
    rng = np.random.default_rng(np.random.SeedSequence([seed, width]))
    matrices = rng.normal(size=(2,width,width))
    matrices /= np.linalg.norm(matrices, axis=-1, keepdims=True)
    programs = [prepare(w, branches, slope, gain)[0] for w in matrices]
    inputs = rng.uniform(-sqrt(3),sqrt(3),(calls,probes,width))
    def read(layer, x, bank=None):
        return propagate(programs[layer], x, slope, gain, samples_per_tooth, 8, pump_interaction=bank)

    # Evaluate each input with the original fresh-pump solver. A batched
    # pass gives the same outputs as the individual six-stream calls.
    flat = inputs.reshape(-1,width)
    fresh_first = read(0, flat).reshape(inputs.shape)
    fresh_pair = read(1, fresh_first.reshape(-1,width)).reshape(inputs.shape)
    targets = inputs @ matrices[0].T
    target_pair = targets @ matrices[1].T
    records = {}
    for policy in ("passive", "restore_each_pulse_energy"):
        banks = [PumpBank(width, return_db, restore=policy!="passive") for _ in matrices]
        readings = []
        sum_added = np.zeros(2)
        for i, x in enumerate(inputs):
            for bank in banks:
                bank.reset_totals()
            y = read(0, x, banks[0])
            z = read(1, y, banks[1])
            if i == 0:
                np.testing.assert_allclose(y, fresh_first[i], rtol=1e-10, atol=1e-10)
                np.testing.assert_allclose(z, fresh_pair[i], rtol=1e-10, atol=1e-10)
            summaries = [bank.summary() for bank in banks]
            sum_added += [x["optical_energy_to_fill_or_restore_fraction_of_nominal"] for x in summaries]
            readings.append(dict(call=i+1, bank=summaries,
                                 mean_fill_or_restore_fraction_by_stage=(sum_added/(i+1)).tolist(),
                                 first_change_vs_fresh=relative(y,fresh_first[i]),
                                 pair_change_vs_fresh=relative(z,fresh_pair[i]),
                                 first_error_vs_native_target=relative(y,targets[i]),
                                 pair_error_vs_native_target=relative(z,target_pair[i]),
                                 fresh_first_error_vs_native_target=relative(fresh_first[i],targets[i]),
                                 fresh_pair_error_vs_native_target=relative(fresh_pair[i],target_pair[i])))
        records[policy] = readings
    return dict(width=width, branches=branches, independent_streams=probes,
                calls_per_unchanged_matrix=calls, seed=seed, slope_multiple=slope,
                terminal_power_gain_db=20., native_photons_per_unit=60000,
                pump_return_loss_db_between_calls=return_db, samples_per_tooth=samples_per_tooth,
                assumptions=[
                    "Two separate, unchanging matrices are used in alternating stage order on each "
                    "vector. Each stage retains one distinct 2T pulse per Fourier pump slot and "
                    "uses it again on the following call to the same stage. This experiment applies "
                    "one specified end-to-end return transmission between uses of each stored pulse.",
                    "The passive case incurs loss on every return. The restored case applies a "
                    "noiseless scalar to reset each pulse's integrated energy to its programmed "
                    "value. All data-dependent in-band waveform and phase changes survive. "
                    "Energy fractions report optical deficits relative to cold launch, excluding "
                    "gain noise, bias, monitoring, delay and switching power. They are not "
                    "additional energy charges on top of the workload ledger.",
                    "Ideal flat phase matching, complete phase-locked return, perfect N-tooth "
                    "pump selector, native fold and band translation. Returns do not inject timing "
                    "jitter or spontaneous noise. Reported MVM errors are deterministic relative "
                    "complex-field RMS across the independent probes for that call.",
                ], policies=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=17)
    parser.add_argument("--return-db", type=float, default=.8)
    args = parser.parse_args()
    print(json.dumps(run(calls=args.calls, return_db=args.return_db), indent=2, allow_nan=False))
