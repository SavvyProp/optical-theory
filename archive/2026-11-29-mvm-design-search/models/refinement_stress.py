"""Evaluate dense-MVM stress cases at the same physical settings as a search point."""
from math import sqrt

import numpy as np

import search_hankel
import search_real_ring
import search_rows
import search_selective
import search_widerange
from coded_multirow import Layout
from multirow_energy import observe, operands, project
from optimization_workload import challenge_cases, dense_case
from pump_reuse import Return, point, propagate
from sfg_system import N


def metrics(out, truth, w, name):
    error = out - truth
    metrics = dict(relative_rms=float(np.sqrt(np.mean(error**2)/np.mean(truth**2))),
                   absolute_rms=float(np.sqrt(np.mean(error**2))),
                   target_max=float(np.max(abs(truth))))
    inside = abs(truth)<=2.5
    if np.any(inside) and np.any(truth[inside]):
        metrics["in_range_relative_rms"] = float(np.sqrt(
            np.mean(error[..., inside]**2)/np.mean(truth[inside]**2)))
    if name.startswith("in_range_code_"):
        energy = np.mean(error**2, axis=tuple(range(error.ndim-2))+(-1,))
        metrics["worst_probe_relative_rms"] = float(np.sqrt(
            (energy/np.mean(truth**2, axis=-1)).max()))
    zero_rows = ~np.any(w, axis=1)
    if zero_rows.any():
        metrics["zero_rows_absolute_rms"] = float(np.sqrt(np.mean(error[..., zero_rows]**2)))
    if name == "aligned_and_cancelling":
        metrics["aligned_absolute_rms"] = float(np.sqrt(np.mean(error[..., 0, :]**2)))
        metrics["null_absolute_rms"] = float(np.sqrt(np.mean(error[..., 1, :]**2)))
    return metrics


def real_ring_readout(c, seed):
    mod = search_real_ring
    d = mod.replace(mod.BASE, slope_ratio=c["slope"], read_rms=c["read_rms"], clip=c["clip"])
    b, _ = mod.electrical(d, .2)
    power = mod.powers(d, .2)
    def raw(w, x):
        return project(mod.TILE, d, b, w, x, 2048, 18, visit_transmission=power)
    w, x = operands(np.random.default_rng(14028), 3)
    width = mod.STATIONS*mod.TILE.rows
    cal = raw(w, x).real.reshape(len(x), -1, width)
    y = (x@w.T).reshape(cal.shape)
    gain = np.repeat(np.sum(cal*y, axis=(0, 2))/np.sum(cal**2, axis=(0, 2)), width)
    rng = np.random.default_rng(seed+1325)
    def read(w, x):
        z = observe(raw(w, x), d, b, rng, 0.)
        return np.clip(gain*z+rng.normal(0., d.output_field_error, z.shape), -d.clip, d.clip)
    return read


def masked_readout(c, seed):
    mod = search_hankel
    schedule = mod.mask_schedule(c)
    nominal = 2*schedule["strips"]*schedule["guard_ratio"]*np.mean(
        1/(schedule["path_transmission"]*schedule["idler_suffix"]))
    b = mod.masked_sources(c, schedule, nominal)
    roots = np.random.SeedSequence(seed).spawn(3)
    noise = np.random.default_rng(roots[1])
    clock_seed = int(np.random.default_rng(roots[2]).integers(2**31))
    def raw(w, x, metrics=None):
        return mod.masked_fields(c, schedule, b, w, x, 8*c["width"], clock_seed, metrics)[0]
    w, x = dense_case(14028, 0, 12)
    d = mod.DESIGN
    receiver = mod._Receiver(b)
    cal_metrics = {}
    gain, rotation = mod.receiver_calibration(c, raw(w,x,cal_metrics), x@w.T, receiver, noise, cal_metrics)
    def read(w, x):
        observations = {}
        z = mod.read_masked(rotation*raw(w, x, observations), c, receiver, noise, observations)
        clip = c.get("clip", d.clip)
        return np.clip(gain*z+noise.normal(0., d.output_field_error, z.shape), -clip, clip)
    def energy(w):
        pumps = mod._program_for(w, c["width"], c, schedule)[0]
        ratio = mod._weighted_pumps(pumps, schedule)/nominal
        rails = b["rails_pj"]
        factor = 1+192/1e6 if c.get("block_calibration") else 1.
        return float(factor*(sum(rails.values())+(ratio-1)*rails["pump"])*1000/N**2)
    read.energy = energy
    return read


def stored_readout(c, seed):
    layout = Layout(columns=N, stride=1, group=64)
    route = Return(c["batch"], loop_db=c["loop_db"], delay_fs=c["delay_fs"],
                   launch_fraction=c["fraction"])
    d, b = point(layout, route, c["slope"])
    signs = np.random.default_rng(1901).choice([-1., 1.], size=N)
    rng = np.random.default_rng(seed)
    w, x = dense_case(14028, 0, route.batch*12)
    x = x.reshape(route.batch,12,N)
    z, _ = propagate(layout, route, c["slope"], w, x, signs)
    gain = np.sum((x@w.T)*z.real, axis=(1, 2))/np.sum(z.real**2, axis=(1, 2))
    def read(w, x):
        # Every slot sees the whole panel. Rotate its order so that a tested
        # vector follows a different one when that physical pump returns.
        probes = np.stack([np.roll(x, slot, axis=0) for slot in range(route.batch)])
        z, _ = propagate(layout, route, c["slope"], w, probes, signs)
        seen = observe(z, d, b, rng, 0.)
        out = np.clip(gain[None, :, None, None]*seen+rng.normal(0., d.output_field_error, seen.shape),
                      -d.clip, d.clip)
        return np.stack([np.roll(out[:, slot], -slot, axis=1) for slot in range(route.batch)])
    return read


def selective_readout(c, seed):
    par, raw, gain, _, _ = search_selective.factory(c, seed, 8)
    _, _, d, b, _, _, _, _ = par
    rng = np.random.default_rng(seed+9137)
    def read(w, x):
        z = observe(raw(w,x), d, b, rng, 0.)
        return np.clip(gain*z+rng.normal(0., d.output_field_error, z.shape), -d.clip,d.clip)
    return read


def rows_readout(provider, config, seed):
    if provider == "search_rows":
        _, tile, d, b, powers = search_rows.ledger(config)
        raw, gain, _, _ = search_rows.factory(config, tile, d, b, powers,
                                              np.random.default_rng(seed), 6)
        measure = observe
    else:
        c = config["settings"]
        _, d, b, _, _, _, _, run, gain = search_widerange.optics(c, seed, 6)
        def raw(w, x):
            return run(w, x, np.arange(len(x))%c["bands"])
        measure = search_widerange.measure
    rng = np.random.default_rng(seed+18479)
    def read(w, x):
        seen = measure(raw(w, x), d, b, rng, 0.)
        return np.clip(gain*seen+rng.normal(0., d.output_field_error, seen.shape), -d.clip, d.clip)
    return read


def challenge(provider, config, seed):
    if provider=="search_archive" and config["design"] in ("bounded launch","charge SFG","circular SFG"):
        provider = "search_rows" if config["design"]=="bounded launch" else "search_hankel"
        config = config["settings"]
    if provider == "search_rows" or (provider=="search_archive" and config["design"] in ("wide","wide robust")):
        read = rows_readout(provider, config, seed)
    elif provider == "search_real_ring":
        read = real_ring_readout(config, seed)
    elif provider == "search_hankel" and config["kind"] == "masked":
        read = masked_readout(config, seed)
    elif provider == "search_archive" and config["design"] == "stored pump":
        read = stored_readout(config["settings"], seed)
    elif provider == "search_archive" and config["design"] == "selective SFG":
        read = selective_readout(config["settings"], seed)
    else:
        raise ValueError(f"No full-system stress panel for {provider} {config}")
    cases = challenge_cases(seed)
    cases["common_dense"] = dense_case(seed, 41, 5)
    pattern = np.ones(N)
    pattern[:N//2-5] = -1
    for code in (2596, 1901, 179891):
        phase_rng = np.random.default_rng(code)
        sx, sy = phase_rng.choice([-1.,1.], (2, N))
        # All physical families receive every crest target. Each exact output
        # magnitude is only 10/sqrt(128), inside even the narrow writer range.
        w = sy[:, None]*(sx*pattern/sqrt(N))[None, :]
        cases[f"in_range_code_{code}"] = (w, np.tile(sx, (4, 1)))
    result = {}
    for name, (w, x) in cases.items():
        result[name] = metrics(read(w, x), x@w.T, w, name)
        if hasattr(read, "energy"):
            result[name]["electrical_fj_mac"] = read.energy(w)
    return result
