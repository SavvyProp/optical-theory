"""Native, independently loaded stress of the parent's frozen DFG-star candidate."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "system"))
from qualify import replay
from crt import CRT
from packet import HPJ, make_matrix


def params():
    rows = [
        json.loads(line)
        for line in (HERE.parent / "system/star-phase-refinement.jsonl").open()
    ]
    picks = [
        r
        for r in rows
        if r["panel"] == "star, aggressive component target"
        and r["config"]["gain_db"] == 27.5
    ]
    chosen = min(picks, key=lambda r: abs(r["config"]["trim_db"] - 0.9))
    c = dict(chosen["config"])
    c.update(
        trim_db=0.9,
        gain_db=27.5,
        walk_ps=0.15,
        isolation_db=40,
        nsp=1.0,
        bright=180000,
        spacing_ghz=25.0,
    )
    return {"source_utc": chosen["utc"], "source_panel": chosen["panel"], "config": c}


def custom_matrix(rng, label):
    n = 64
    if label in ("aligned", "rank_one_random", "aligned_eighth", "aligned_sixtyfourth"):
        return np.ones((n, n)) / 8
    if label in ("householder", "householder_aligned"):
        return np.eye(n) - 2 * np.ones((n, n)) / n
    if label in ("dense_contracted", "dense_contracted_aligned"):
        return 0.5 * (np.eye(n) + np.ones((n, n)) / n)
    if label in ("nearly_aligned_full", "nearly_aligned_null"):
        w = 0.7 * np.ones((n, n)) / 8 + 0.3 * np.linalg.qr(rng.normal(size=(n, n)))[0]
        return w / np.linalg.norm(w, axis=1)[:, None]
    if label == "norm_one_aligned":
        return np.ones((n, n)) / n
    if label == "zero":
        return np.zeros((n, n))
    if label in ("identity", "identity_aligned", "identity_peakcode"):
        return np.eye(n)
    if label == "dense":
        return make_matrix(rng, n, "dense")
    if label == "orthogonal":
        return np.linalg.qr(rng.normal(size=(n, n)))[0]
    if label == "rank_half":
        u = np.linalg.qr(rng.normal(size=(n, n)))[0][:, :32]
        v = np.linalg.qr(rng.normal(size=(n, n)))[0][:, :32]
        w = u @ v.T
        return w / np.linalg.norm(w, axis=1)[:, None]
    if label == "zero_rows":
        w = make_matrix(rng, n, "dense")
        w[::4] = 0
        return w
    if label == "signed_orthogonal_peak":
        h = np.array([[1.0]])
        for _ in range(6):
            h = np.block([[h, h], [h, -h]])
        return h / 8
    if label in ("anti", "antialigned_null"):
        return np.fliplr(np.eye(n)) if label == "anti" else np.ones((n, n)) / 8
    raise ValueError(label)


def custom_inputs(rng, kind, streams):
    if kind in (
        "aligned",
        "signed_orthogonal_peak",
        "householder_aligned",
        "dense_contracted_aligned",
        "nearly_aligned_full",
        "norm_one_aligned",
        "identity_aligned",
    ):
        return np.ones((streams, 64))
    if kind in ("aligned_eighth", "aligned_sixtyfourth"):
        return np.ones((streams, 64)) / (8.0 if kind == "aligned_eighth" else 64.0)
    if kind in ("antialigned_null", "nearly_aligned_null"):
        return np.broadcast_to((-1.0) ** np.arange(64), (streams, 64))
    return rng.uniform(-np.sqrt(3), np.sqrt(3), (streams, 64))


def stress(c, seed, kind, calls, streams=2, depth=2):
    """Use absolute unit-input reference for dark outputs and null vectors."""
    rng = np.random.default_rng(seed)
    stages = []
    weights = []
    states = []
    ret = [None] * depth
    f = np.arange(64)
    rule = c.get("native_phase_code", "flat")
    if rule == "quadratic":
        theta = np.pi * f * f / 64
    elif rule == "rudin_shapiro":
        theta = np.pi * np.array(
            [
                sum(
                    a == b == "1"
                    for a, b in zip(format(k, "06b"), format(k, "06b")[1:])
                )
                % 2
                for k in f
            ]
        )
    elif rule == "random":
        theta = np.random.default_rng(73941).uniform(-np.pi, np.pi, size=64)
    elif rule == "flat":
        theta = np.zeros(64)
    else:
        raise ValueError(rule)
    carrier = np.exp(1j * theta)
    for k in range(depth):
        cc = dict(c, device=seed + 127 * k, seed=seed)
        model = CRT(cc)
        w = custom_matrix(rng, kind)
        if rule == "flat":
            model.program(w)
        else:
            model.tone *= carrier[:, None]
            physical = carrier[:, None] * w * carrier[None, :]
            if c.get("isolation_db", 300) < 150 and c.get("cancel_leak", True):
                # The shared compiler subtracts the unchirped leakage itself.
                physical += np.diag(model.leakage() * (1 - carrier**2))
            model.program(physical)
        sh = model.encode(rng.uniform(-np.sqrt(3), np.sqrt(3), (6, 64)))
        _, model.mean, _ = model.flow(sh, rng, training=True, dynamic=False)
        stages.append(model)
        weights.append(w)
        states.append(
            np.full(
                streams,
                min(cc["cap_db"], cc["gain_db"] + cc["trim_db"]) * np.log(10) / 10,
            )
        )
    diag = [
        dict(
            error=0.0,
            target=0.0,
            input_power=0.0,
            native_error=0.0,
            native_target=0.0,
            dark=0.0,
            dark_count=0,
            data_count=0,
            scalars=[],
            pump=[],
            amp=[],
            ase=[],
            dpl=[],
            tails=[],
            peak_mw=0.0,
            target_mw=0.0,
            target_energy_pj=0.0,
            clean_energy_pj=0.0,
            input_mw=0.0,
            max_dark=0.0,
        )
        for _ in range(depth)
    ]
    for visit in range(calls):
        x = custom_inputs(rng, kind, streams)
        if kind == "identity_peakcode":
            x = np.broadcast_to(
                np.where(np.real(carrier) >= 0, 1.0, -1.0), (streams, 64)
            )
        truth = x
        field = stages[0].encode(x)
        original = stages[0].encode(x)
        for k, (m, w, d) in enumerate(zip(stages, weights, diag)):
            truth = truth @ w.T
            want = m.encode(truth)
            unit = m.bright * HPJ * 1000 / (1000 / c["spacing_ghz"])
            d["input_mw"] = max(
                d["input_mw"], float(np.max(abs(field[:, m.window]) ** 2) * unit)
            )
            d["target_mw"] = max(
                d["target_mw"], float(np.max(abs(want[:, m.window]) ** 2) * unit)
            )
            d["target_energy_pj"] = max(
                d["target_energy_pj"],
                float(
                    np.max(np.mean(abs(want[:, m.window]) ** 2, axis=1))
                    * m.bright
                    * HPJ
                ),
            )
            pre, stored, stat = m.flow(field, rng, return_data=ret[k])
            if not np.isfinite(pre).all():
                raise FloatingPointError("nonfinite depleted optical field")
            if c["reads"] > 1:
                ret[k] = stored
            field, states[k], amp, ase = m.amplify(pre, states[k], rng, True)
            if not np.isfinite(field).all():
                raise FloatingPointError("nonfinite saturated amplifier field")
            measured = field[:, m.window]
            target = want[:, m.window]
            clean = m.clean[:, m.window]
            native = (
                np.fft.fft(field[:, m.sl], axis=-1)[:, m.grid] / m.fs * carrier.conj()
            )
            d["error"] += float(np.sum(abs(measured - target) ** 2))
            d["target"] += float(np.sum(abs(target) ** 2))
            d["input_power"] += float(np.sum(abs(original[:, m.window]) ** 2))
            d["native_error"] += float(np.sum(abs(native - truth) ** 2))
            d["native_target"] += float(np.sum(abs(truth) ** 2))
            null = abs(truth) < 1e-12
            d["dark"] += float(np.sum(abs(native[null]) ** 2))
            d["dark_count"] += int(np.sum(null))
            d["data_count"] += truth.size
            if null.any():
                d["max_dark"] = max(d["max_dark"], float(abs(native[null]).max()))
            valid = np.sum(abs(target) ** 2, axis=1) > 1e-20
            if valid.any():
                gain = abs(
                    np.sum((clean * target.conj())[valid], axis=1)
                    / np.sum(abs(target[valid]) ** 2, axis=1)
                )
                d["scalars"].extend((20 * np.log10(np.maximum(gain, 1e-20))).tolist())
            d["peak_mw"] = max(d["peak_mw"], float(np.max(abs(clean) ** 2) * unit))
            d["clean_energy_pj"] = max(
                d["clean_energy_pj"],
                float(np.max(np.mean(abs(clean) ** 2, axis=1)) * m.bright * HPJ),
            )
            for key, v in [
                ("amp", amp),
                ("ase", ase),
                ("pump", stat["pump_pj"]),
                ("dpl", stat["depletion"]),
                (
                    "tails",
                    np.sum(abs(m.clean[:, ~m.window]) ** 2)
                    / max(1e-20, np.sum(abs(m.clean) ** 2)),
                ),
            ]:
                d[key].append(float(v))
    results = []
    for w, d in zip(weights, diag):
        reads = c["reads"]
        pump = (d["pump"][0] + (reads - 1) * np.mean(d["pump"][1:])) / reads
        soa = float(np.mean(d["amp"]))
        ase = float(np.mean(d["ase"]))
        energy = float(pump + soa + ase)
        results.append(
            dict(
                rank=int(np.linalg.matrix_rank(w)),
                full_rms=(
                    None if d["target"] < 1e-16 else math.sqrt(d["error"] / d["target"])
                ),
                native_rms=(
                    None
                    if d["native_target"] < 1e-16
                    else math.sqrt(d["native_error"] / d["native_target"])
                ),
                output_error_relative_to_original_input=math.sqrt(
                    d["error"] / max(d["input_power"], 1e-20)
                ),
                dark_native_rms_field_units=(
                    math.sqrt(d["dark"] / d["dark_count"]) if d["dark_count"] else None
                ),
                dark_native_peak_field_units=d["max_dark"] if d["dark_count"] else None,
                dark_samples=d["dark_count"],
                total_native_samples=d["data_count"],
                min_loaded_gain_db=min(d["scalars"]) if d["scalars"] else None,
                relative_time_spill=float(np.mean(d["tails"])),
                mean_pump_depletion=float(np.mean(d["dpl"])),
                core_pj=energy,
                core_fj_mac=energy * 1000 / 4096,
                pump_pj=float(pump),
                soa_pj=soa,
                ase_pj=ase,
                input_max_mw=d["input_mw"],
                desired_temporal_peak_mw=d["target_mw"],
                actual_clean_peak_mw=d["peak_mw"],
                desired_brightest_packet_pj=d["target_energy_pj"],
                actual_brightest_packet_pj=d["clean_energy_pj"],
            )
        )
    return dict(matrix=kind, calls=calls, streams=streams, seed=seed, stages=results)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--calls", type=int, default=12)
    ap.add_argument("--kind", choices=["standard", "custom", "all"], default="all")
    args = ap.parse_args()
    frozen = HERE / "frozen-star.json"
    if not frozen.exists():
        frozen.write_text(json.dumps(params(), indent=2) + "\n")
    c = json.loads(frozen.read_text())["config"]
    with args.out.open("w") as out:
        for k in range(args.seeds):
            seed = 1943767 + k
            if args.kind in ("standard", "all"):
                for label in ["dense", "orthogonal", "permutation", "edge", "rank-one"]:
                    r = replay(c, seed, label, args.calls, 2)
                    out.write(
                        json.dumps(dict(method="qualify.replay", **r), allow_nan=False)
                        + "\n"
                    )
                    out.flush()
            if args.kind in ("custom", "all"):
                for label in [
                    "zero",
                    "zero_rows",
                    "rank_half",
                    "anti",
                    "identity",
                    "signed_orthogonal_peak",
                    "rank_one_random",
                    "antialigned_null",
                    "aligned",
                    "aligned_eighth",
                    "aligned_sixtyfourth",
                ]:
                    per = (
                        3
                        if label.startswith("aligned")
                        or label == "signed_orthogonal_peak"
                        else args.calls
                    )
                    # Keep well beyond full-scale tests single-stage. The ideal
                    # second-stage aligned peak is reported analytically.
                    depth = 1 if label == "aligned" else 2
                    try:
                        with np.errstate(over="raise", invalid="raise", divide="raise"):
                            r = stress(c, seed, label, per, 1 if per == 3 else 2, depth)
                    except (FloatingPointError, OverflowError) as ex:
                        r = dict(
                            seed=seed,
                            matrix=label,
                            calls=per,
                            streams=1 if per == 3 else 2,
                            solver_failure=str(ex),
                        )
                    out.write(
                        json.dumps(
                            dict(method="custom native load", **r), allow_nan=False
                        )
                        + "\n"
                    )
                    out.flush()


if __name__ == "__main__":
    main()
