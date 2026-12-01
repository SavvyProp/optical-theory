"""Batch a shared dense matrix across vectors by returning each depleted SFG pump.

Run python3 models/pump_reuse.py --propagate for an end-to-end field check.
"""
import argparse
from dataclasses import dataclass, replace
from math import sqrt

import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipj

from coded_multirow import Layout, demodulate, pump_for, verify
from multirow_energy import Tile, budget
from sfg_system import COUPLING, Design, N, mix, to_spectrum, to_time


@dataclass(frozen=True)
class Return:
    batch: int
    loop_db: float = 0.8       # linear pump loss per round trip
    inject_db: float = 0.5     # pump loading path
    data_db: float = 0.2       # excess loss for input temporal routing
    overhead_pj: float = 2.0   # all incremental routing, timing and receiver gain setting / vector
    delay_fs: float = 0.0      # residual pump group delay per round trip, center phase locked
    launch_fraction: float = 1.0  # scale only the shaped-pump rail following source allocation

    def __post_init__(self):
        if (self.batch < 1 or not 0 < self.launch_fraction <= 1 or
                min(self.loop_db, self.inject_db, self.data_db, self.overhead_pj) < 0):
            raise ValueError("Require positive batch and nonnegative losses and overhead.")

    @property
    def transmission(self):
        return 10**(-self.loop_db/10)

    @property
    def pump_factor(self):
        # Passive decay: full nominal pump at the LAST use, discounted only by batch.
        return 10**(self.inject_db/10) * self.transmission**(1-self.batch) / self.batch


def point(layout, route, slope):
    device = Design(slope_ratio=slope)
    device = replace(device,
                     input_transmission=device.input_transmission * 10**(-route.data_db/10),
                     weight_efficiency=device.weight_efficiency * 0.5 / route.pump_factor,
                     control_mw=device.control_mw + route.overhead_pj * device.gvectors_per_second)
    tile = Tile(layout.rows, layout.columns, layout.group)
    reference = budget(tile, device, isolated=True, quadrature_load=2.)
    return device, replace(reference, pump=reference.pump*route.launch_fraction)


def empty_idler_mix(data, pump, coupling):
    """Exact real-phase three-wave solution pointwise for an initially empty idler."""
    data_mag, pump_mag = np.abs(data), np.abs(pump)
    small, large = np.minimum(data_mag, pump_mag), np.maximum(data_mag, pump_mag)
    modulus = np.divide(small, large, out=np.zeros_like(small), where=large > 0)
    sn, cn, dn, _ = ellipj(coupling * large, modulus**2)
    data_out = data * np.where(data_mag <= pump_mag, cn, dn)
    pump_out = pump * np.where(pump_mag < data_mag, cn, dn)
    phase = np.divide(data * pump, data_mag * pump_mag, out=np.zeros_like(data),
                      where=(data_mag * pump_mag) > 0)
    idler = small * sn * phase
    return data_out, pump_out, idler


def verify_solver():
    rng = np.random.default_rng(13)
    data, pump = 2000*(rng.normal(size=(2, 1, 128)) + 1j*rng.normal(size=(2, 1, 128)))
    a, p, c = empty_idler_mix(data, pump, COUPLING)
    archived_a, archived_c = mix(data, pump, np.zeros_like(data), 48)
    archived_p, _ = mix(pump, data, np.zeros_like(pump), 48)
    for actual, archived in ((a, archived_a), (p, archived_p), (c, archived_c)):
        np.testing.assert_allclose(actual, archived, atol=1e-7, rtol=1e-10)
    for incident, residual in ((data, a), (pump, p)):
        np.testing.assert_allclose(abs(incident)**2, abs(residual)**2 + abs(c)**2, rtol=1e-10)


def propagate(layout, route, slope, w, inputs, signs, samples=1024):
    """Inputs shape (batch, trials, 128); trials are independent whole batches."""
    if inputs.shape[0] != route.batch or layout.columns != N or layout.stride != 1:
        raise ValueError("Use complete batches and the full-width, two-row quadrature tile.")
    d, b = point(layout, route, slope)
    signal_scale = sqrt(b.signal / (d.collection*b.transfer))
    weight_scale = sqrt(route.launch_fraction*b.transfer) / (COUPLING*sqrt(slope))
    hop = 10**(-d.hop_db/20)
    loop = sqrt(route.transmission)
    freqs = (np.arange(layout.tones) - (layout.tones-1)/2) * 50e9
    round_trip = loop * np.exp(-2j*np.pi*freqs*route.delay_fs*1e-15)
    normalized_idlers = np.zeros(inputs.shape, dtype=complex)
    depletion = []
    input_field = signal_scale * to_time(signs * inputs, samples)

    for group in range(0, N, layout.group):
        data = input_field.copy()
        for depth, start in enumerate(range(group, group+layout.group, layout.rows)):
            rows = slice(start, start+layout.rows)
            programmed = pump_for(layout, w[rows] * signs)
            first_pump = weight_scale*loop**(1-route.batch)*to_time(programmed, samples)/hop**depth
            pump = np.broadcast_to(first_pump, data[0].shape)
            for slot in range(route.batch):
                incident_power = np.sum(abs(pump)**2, axis=-1)
                residual, returned, idler = empty_idler_mix(data[slot], pump, COUPLING*sqrt(slope))
                lost_to_sfg = np.sum(abs(idler)**2, axis=-1) / incident_power
                depletion.append(lost_to_sfg)
                target_modes = to_spectrum(idler)[:, layout.outputs]
                normalized_idlers[slot, :, rows] = demodulate(layout, target_modes)/(
                    signal_scale*sqrt(b.transfer))
                data[slot] = hop * residual
                if slot+1 < route.batch:
                    # Ideal flat bandpass on the original 129 pump teeth, then measured/assumed linear loss.
                    pump = to_time(round_trip * to_spectrum(returned)[:, :layout.tones], samples)
    return normalized_idlers, np.array(depletion)


def ensemble(layout, route, slope, tests, trials, seed, shared_panel=False):
    d, b = point(layout, route, slope)
    signs = np.random.default_rng(1901).choice([-1., 1.], size=N)
    gains = []
    squared, reference = np.zeros(route.batch), np.zeros(route.batch)
    depletions, matrix_errors = [], []
    for index in range(tests+1):
        rng = np.random.default_rng(seed+index)
        if shared_panel:
            from optimization_workload import dense_case
            w, x = dense_case(seed if index else 14028, max(0,index-1), route.batch*trials)
            x = x.reshape(route.batch,trials,N)
        else:
            w = rng.normal(size=(N, N))
            w /= np.linalg.norm(w, axis=-1, keepdims=True)
            x = rng.uniform(-sqrt(3), sqrt(3), (route.batch, trials, N))
        target = x @ w.T
        z, depletion = propagate(layout, route, slope, w, x, signs)
        if index == 0:
            doubled, _ = propagate(layout, route, slope, w, x[:, :1], signs, samples=2048)
            diff = np.linalg.norm(z[:, :1]-doubled)/np.linalg.norm(target[:, :1])
            assert diff < 0.001, f"Refine temporal grid: {diff}"
            gains = np.sum(target*z.real, axis=(1, 2)) / np.sum(z.real**2, axis=(1, 2))
            continue
        ref = sqrt(b.reference)
        field = sqrt(b.signal) * z
        shape = (32,) + z.shape
        counts = (rng.poisson(abs(field+ref)**2/2, shape)
                  - rng.poisson(abs(field-ref)**2/2, shape)).astype(float)
        reset = 2*1.380649e-23*300*d.reset_cap_ff*1e-15/(1.602176634e-19)**2
        counts += rng.normal(0, sqrt(reset+d.receiver_electrons_rms**2), shape)
        read = gains[None, :, None, None] * counts/(2*ref*sqrt(b.signal))
        out = np.clip(read + rng.normal(0, d.output_field_error, shape), -d.clip, d.clip)
        se = np.sum((out-target)**2, axis=(0, 2, 3))
        energy = np.sum(target**2, axis=(1, 2)) * shape[0]
        squared += se
        reference += energy
        matrix_errors.append(sqrt(np.sum(se)/np.sum(energy)))
        depletions.append(depletion.ravel())
    print("  fixed per-slot gains:", " ".join(f"{gain:.4f}" for gain in gains))
    print("  pooled restored RMS by slot:", " ".join(f"{v:.2%}" for v in np.sqrt(squared/reference)))
    print(f"  RMS pooled across slots {sqrt(squared.sum()/reference.sum()):.2%}, "
          f"held-out matrix range {min(matrix_errors):.2%} to {max(matrix_errors):.2%}")
    print(f"  generated idlers consumed mean {np.mean(depletions):.2%}, "
          f"max {np.max(depletions):.2%} of each incident pump's photons")
    if route.batch > 1:
        # Present the same last input after either a dark or a random prefix of vectors.
        dark_prefix = x.copy()
        dark_prefix[:-1] = 0
        after_dark, _ = propagate(layout, route, slope, w, dark_prefix, signs)
        change = np.linalg.norm(gains[-1] * (after_dark[-1]-z[-1]).real)
        print(f"  changing the prefix to zero on the last matrix shifts the final "
              f"pre-read field by {change/np.linalg.norm(target[-1]):.2%} of target RMS")
    return dict(rms=sqrt(squared.sum()/reference.sum()), rms_worst=max(matrix_errors),
                rms_per_matrix=matrix_errors, rms_per_slot=np.sqrt(squared/reference).tolist(),
                max_pump_depletion=float(np.max(depletions)), calibration_gains=gains.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=3)
    parser.add_argument("--slope", type=float, default=5.)
    parser.add_argument("--loop-db", type=float, default=.8)
    parser.add_argument("--delay-fs", type=float, default=0.)
    parser.add_argument("--launch-fraction", type=float, default=1., help="pump power relative to nominal")
    parser.add_argument("--matrices", type=int, default=8)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7432)
    parser.add_argument("--propagate", action="store_true")
    args = parser.parse_args()
    if (min(args.batch, args.slope, args.matrices, args.trials) <= 0 or args.loop_db < 0 or
            not 0 < args.launch_fraction <= 1 or args.seed < 0):
        parser.error("Require positive sizes/slope, nonnegative loss and seed, and launch fraction in (0,1].")
    layout = Layout()
    verify(layout)
    verify_solver()
    route = Return(args.batch, args.loop_db, delay_fs=args.delay_fs, launch_fraction=args.launch_fraction)
    print("Batch; effective pump multiplier; isolated fJ/MAC at slopes 1x, 4x, 6x; 10 fJ/MAC crossover")
    for batch in sorted({1, 2, 3, 4, 6, 8, args.batch}):
        cfg = replace(route, batch=batch)
        energies = [point(layout, cfg, s)[1].total for s in (1., 4., 6.)]
        threshold = brentq(lambda s: point(layout, cfg, s)[1].total-10., .01, 512.)
        print(f"{batch:2d}  {cfg.pump_factor*cfg.launch_fraction:.3f}  ", *(f"{e:.3f}" for e in energies), f" {threshold:.2f}x")
    d, b = point(layout, route, args.slope)
    print(f"Selected {b.total:.3f} fJ/MAC, {b.total*N*N/1000:.2f} pJ/vector; "
          f"pump {b.pump:.3f}, regeneration {b.regen:.3f}, LO {b.lo:.3f}, "
          f"electronics/control {b.electronic:.3f}, initial source/driver {b.initial:.3f} fJ/MAC")
    if args.propagate:
        ensemble(layout, route, args.slope, args.matrices, args.trials, args.seed)


if __name__ == "__main__":
    main()
