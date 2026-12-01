"""A complete conditional two-loop SFG stage using forty fitted input phase masks."""

import json
from math import ceil, exp, gcd, sqrt, log2

import numpy as np
from scipy.optimize import minimize_scalar

from hankel_completed_masks import fit_phases, truncated_ramps
from pump_reuse import empty_idler_mix
from sfg_system import COUPLING, N, to_spectrum, to_time


def stage(
    w,
    d,
    h,
    seed,
    mask_db,
    planned_rms=0.10,
    preset=None,
    bands=None,
    lanes=None,
    rate=0.25,
    slope=4.0,
    pump_scale=1.0,
):
    k = len(h)
    if lanes is None:
        lanes = 2 if k <= 40 else 4
    assert k % lanes == 0
    visits = k // lanes
    # Visit m is on lane m%lanes and lap m//lanes. Each lane detects all rows.
    frame, pulse = 1000 / rate, 20.0
    slot = frame / visits
    assert slot >= pulse + 160
    nslot = ceil((260 + 200) / slot)
    while gcd(nslot, visits) != 1:
        nslot += 1
    trip = slot * nslot
    in_flight = ceil(((visits - 1) * trip + 260) / frame)
    norms = np.linalg.norm(h, axis=1)
    order = np.argsort(norms)[::-1]
    h, d, norms = h[order], d[order], norms[order]
    data_mask = d
    programmed = h
    lo_phase = np.ones((k, N), complex)
    controls = N if bands is None else bands
    delay_bits = 0
    reference_extra = 1.0
    if bands is not None:
        step = np.exp(2j * np.pi * (order + 0.5) / (2 * k))
        ramp = step[:, None] ** np.arange(N)
        data_mask = d / ramp
        programmed = h * step[:, None] ** np.arange(2 * N - 1)
        lo_phase = ramp.conj()
        if bands == 0:
            np.testing.assert_allclose(data_mask, 1.0, atol=2e-13)
        delay_bits = ceil(log2(k))
        # A reference packet with 1.5T energy covers any delay up to T/2.
        # Estimate 0.2 dB excess per binary delay stage.
        reference_extra = 1.5 * 10 ** (0.02 * delay_bits)
    power = (
        0.85
        / lanes
        * 10 ** (-(0.2 + mask_db + (0.2 + 0.2 + mask_db) * (np.arange(k) // lanes)) / 10)
    )
    haddr = np.add.outer(np.arange(N), np.arange(N))
    partial_power = np.sum(abs(h[:, haddr] * d[:, None, :]) ** 2) / N
    beta_error = np.linalg.norm(np.sum(h[:, haddr] * d[:, None, :], axis=0).real - w) / sqrt(N)
    target_read = planned_rms**2 - beta_error**2 - 0.02**2 - 0.02**2
    if preset is None and target_read <= 0:
        raise ValueError("Representation consumes the receiver error allowance.")
    eps = 1.602176634e-19
    reset = 2 * 1.380649e-23 * 300 * 2e-15 / eps**2 + 10.0**2
    elec_var = lanes * reset
    lam_data, lam_idler = 1540e-9, 551e-9
    photon = lambda l: 6.62607015e-34 * 299792458 / l * 1e12
    carrier = 2 * N * photon(lam_data) * 9 / (0.4 * 0.8)
    pump_coeff = np.sum(norms**2 / power) / (0.8 * 0.008 * slope * 0.25)

    def allocation(z):
        lo = partial_power / (4 * target_read) + exp(z)
        beta2 = (k + elec_var / lo) / (4 * target_read - partial_power / lo)
        D = sqrt(beta2 * pump_coeff / carrier)
        pump = beta2 * pump_coeff / D
        lo_pj = N * k * lo * photon(lam_idler) / 0.25 * reference_extra
        return D, lo, beta2, pump, carrier * D, lo_pj

    if preset is None:
        opt = minimize_scalar(lambda z: sum(allocation(z)[3:]), bounds=(-5, 15), method="bounded")
        D, L, beta2, pump_pj, carriers_pj, lo_pj = allocation(opt.x)
        D /= pump_scale
        pump_pj *= pump_scale
        carriers_pj /= pump_scale
    else:
        D, L, beta2, gain = preset
        pump_pj = beta2 * pump_coeff / D
        carriers_pj = carrier * D
        lo_pj = N * k * L * photon(lam_idler) / 0.25 * reference_extra
    # The integrator is read once per row on each lane. A separate, assumed
    # per-slot switch energy steers photocurrent to the in-flight vector.
    rails = dict(
        pump=pump_pj,
        native_input_and_output_carriers=carriers_pj,
        lo=lo_pj,
        receiver=120 * lanes * N / 1000,
        charge_steering=5 * k * N / 1000,
        drivers=2 * 60 * N / 1000,
        shared_control=5 / rate,
        route_hold=2.0,
        dynamic_phase_settings=60 * k * controls / 1000,
        lo_ramp_controls=60 * k * (delay_bits + 1) / 1000 if delay_bits else 0.0,
    )

    def fields(x, samples):
        z = np.zeros((len(x), k, N), complex)
        n = np.arange(N)
        for lane in range(lanes):
            first = lane
            signal = np.zeros((len(x), samples), complex)
            signal[:, n] = sqrt(D * power[first]) * x * data_mask[first]
            data = to_time(signal, samples)
            for m in range(lane, k, lanes):
                # Spectral reversal gives logical weight h[i+c] at idler 2N−2−i.
                p = np.zeros(samples, complex)
                p[2 * N - 2 - np.arange(2 * N - 1)] = (
                    programmed[m] * sqrt(beta2 / (0.8 * D * power[m])) / (COUPLING * sqrt(slope))
                )
                data, _, idler = empty_idler_mix(data, to_time(p, samples), COUPLING * sqrt(slope))
                z[:, m] = lo_phase[m] * sqrt(0.8) * to_spectrum(idler)[:, 2 * N - 2 - n]
                if m + lanes < k:
                    bands = (
                        to_spectrum(data)[:, n]
                        * data_mask[m + lanes]
                        * data_mask[m].conj()
                        * sqrt(power[m + lanes] / power[m])
                    )
                    data = to_time(bands, samples)
        return z

    rng = np.random.default_rng(seed + 1603)
    x = rng.uniform(-sqrt(3), sqrt(3), (12, N))
    z = fields(x, 1024)
    fine = fields(x[:1], 2048)
    truth = x @ w.T
    ideal = np.sum(z.real, axis=1) / sqrt(beta2)
    if preset is None:
        gain = float(np.sum(ideal * truth) / np.sum(ideal**2))
    refinement = float(
        np.linalg.norm(np.sum(fine - z[:1], axis=1)) / (sqrt(beta2) * np.linalg.norm(truth[:1]))
    )
    # Independent balanced Poisson differences summed in charge. Two resets
    # are paid, one per lane integrator. The writer only operates once.
    plus = np.sum(abs(sqrt(L) + z) ** 2 / 2, axis=1)
    minus = np.sum(abs(sqrt(L) - z) ** 2 / 2, axis=1)
    shape = (48, *plus.shape)
    delta = (
        rng.poisson(plus, shape) - rng.poisson(minus, shape) + rng.normal(0, sqrt(elec_var), shape)
    )
    out = np.clip(gain * delta / (2 * sqrt(L * beta2)) + rng.normal(0, 0.02, shape), -3, 3)
    return dict(
        rate_gvec_s=rate,
        visits=k,
        lanes=lanes,
        passes_per_lane=visits,
        slot_ps=slot,
        loop_ps=trip,
        guides=lanes,
        balanced_receivers=lanes * N,
        integrator_cells=lanes * N * in_flight,
        mask_phase_shifters=lanes * controls,
        phase_bands=controls,
        lo_delay_stages=lanes * delay_bits,
        lo_common_phase_shifters=lanes if delay_bits else 0,
        mask_loss_per_visit_db=mask_db,
        source_efficiency_pump=0.25,
        slope_ratio=slope,
        mask_settings=k * controls,
        planned_rms=planned_rms,
        pump_scale=pump_scale,
        factory_gain=gain,
        energy_fj_mac=sum(rails.values()) * 1000 / N**2,
        rails_pj=rails,
        conditional_resident_mask_energy_fj_mac=(
            sum(rails.values()) - rails["dynamic_phase_settings"]
        )
        * 1000
        / N**2,
        per_visit_active_receiver_extra_fj_mac=120 * (k - lanes) / N,
        ideal_representation_rms=beta_error,
        launched_tooth_photons=D,
        detected_lo_photons_per_row_visit=L,
        planned_equal_gain_photons=beta2,
        rms_regenerated=float(np.sqrt(np.mean((out - truth) ** 2) / np.mean(truth**2))),
        rms_deterministic=float(np.linalg.norm(gain * ideal - truth) / np.linalg.norm(truth)),
        refinement=refinement,
        physical_mask_programming="60 fJ per fresh phase setting",
        notes="128 charge channels per lane with independent phase references. Full nonlinear guide and filter/reweight surviving data. Fresh W compilation upstream unpriced. 120 fJ per completed lane-row read, assumed 5 fJ per steering event, 2 pJ route/hold. Brightness, LO and beta fixed from separate factory W.",
    )


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=31951)
    p.add_argument("--matrices", type=int, default=2)
    p.add_argument("--output", type=Path)
    p.add_argument("--slots", type=int, default=40)
    p.add_argument("--lanes", type=int)
    p.add_argument("--rate", type=float, default=0.25)
    p.add_argument("--slope", type=float, default=4.0)
    p.add_argument("--pump-scale", type=float, default=1.0)
    p.add_argument(
        "--phase-bands",
        type=int,
        help="Zero uses fixed geometric ramps; a positive divisor of 128 fits that many residual phase bands.",
    )
    p.add_argument("--targets", nargs="+", type=float, default=(0.06, 0.08, 0.10))
    args = p.parse_args()
    import sys

    out = args.output.open("x") if args.output else sys.stdout
    presets = {}
    for matrix in range(-1, args.matrices):
        seed = args.seed + matrix
        rng = np.random.default_rng(seed)
        w = rng.normal(size=(N, N))
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        theta = None
        if args.phase_bands == 0:
            d, h = truncated_ramps(w, args.slots)
        else:
            for lam in (3.0, 1.0):
                d, h, theta, it = fit_phases(
                    w, args.slots, lam, initial=theta, groups=args.phase_bands
                )
        for mask_db in (0.0,) if args.phase_bands == 0 else (0.2, 1.2):
            for target in args.targets:
                key = (mask_db, target)
                r = stage(
                    w,
                    d,
                    h,
                    seed,
                    mask_db,
                    target,
                    presets.get(key),
                    args.phase_bands,
                    args.lanes,
                    args.rate,
                    args.slope,
                    args.pump_scale,
                )
                if matrix < 0:
                    presets[key] = tuple(
                        r[name]
                        for name in (
                            "launched_tooth_photons",
                            "detected_lo_photons_per_row_visit",
                            "planned_equal_gain_photons",
                            "factory_gain",
                        )
                    )
                else:
                    print(
                        json.dumps(dict(matrix_seed=seed, factory_seed=args.seed - 1, **r)),
                        file=out,
                        flush=True,
                    )
    if args.output:
        out.close()
