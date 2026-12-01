"""Search the density/energy tradeoff of input replay at fixed vector launch spacing.

The scalar energy score changes only the frozen matrix pump in proportion to the
input copy power needed at its entrance, plus new input RF. The full-system
optimizer separately propagates time-domain fields and measures actual meters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

from input_replay import evaluate

HERE = Path(__file__).resolve().parent
FROZEN = json.loads(
    (HERE.parent / "eight-rail-dot-1h/qualification/901-two-word-independent.json").read_text()
)
MATRIX = sum(float(s["matrix_fj"]) for s in FROZEN["stages"]) / len(FROZEN["stages"])
OTHER = float(FROZEN["mean_total_fj"]) - MATRIX


def summarize(spec, reference):
    r = evaluate(**spec)
    ring = r["ring"]
    # The exposure before make-up is normalized per MVM. This diagnostic
    # deliberately holds the output bank, matrix coupling and input amp fixed.
    matrix = MATRIX * r["mean_inverse_input_power"] / reference
    k = r["slots"] // r["burst"]
    prior_rms = ring.get("waveform_rms", 0.0)
    residual = ring.get("residual_field_relative_to_weakest_copy", 0.0)
    return dict(
        spec=spec,
        screen_fj_mac=matrix + OTHER + r["rf_fj_mac"],
        eps_static_waveform=prior_rms,
        field_residue_upper=residual,
        input_wgt_ratio=r["mean_inverse_input_power"] / reference,
        rf_fj_mac=r["rf_fj_mac"],
        area_mm2=r["area_mm2"],
        added_ports=r["additional_data_fiber_ports"],
        laps=k if ring else 0,
        peak_v=ring.get("peak_v", 0.0),
    )


def grid(m, card, half, rng, sample):
    for slot in (120.0, 130.0, 140.0, 150.0, 160.0, 170.0, 180.0, 190.0, 200.0):
        base = dict(m=m, slot_ps=slot, card=card, half_fanout=half)
        yield dict(base, family="tree")
        for edge in (0.54, 0.75, 1.2):
            for levels in (1, 2, 3):
                yield dict(base, family="fiber_arms", fiber_levels=levels, fiber_interface_db=edge)
            yield dict(base, family="fiber_tree", fiber_interface_db=edge)
        for B in (1, 2, 4, 8):
            if B >= 1024 // m:
                continue
            for length in (4.5, 9.0, 15.0):
                yield dict(base, family="fixed", burst=B, electrode_mm=length)
                yield dict(base, family="variable", burst=B, electrode_mm=length)
    for _ in range(sample):
        B = rng.choice([x for x in (1, 2, 4, 8, 16) if x < 1024 // m])
        family = rng.choice(["variable", "variable", "variable", "fixed"])
        slot = rng.randrange(120, 206, 2)
        settings = dict(
            m=m,
            family=family,
            slot_ps=slot,
            card=card,
            half_fanout=half,
            burst=B,
            electrode_mm=rng.choice([3.0, 4.5, 6.0, 7.5, 9.0, 12.0, 15.0, 18.0]),
            margin_ps=rng.choice([6.0, 10.0, 16.0, 24.0]),
            edge_ps=rng.choice([8.0, 16.0, 24.0, 32.0]),
            rf_group=rng.choice([1, 2, 4]),
            exponent=rng.choice([0, 0.25, 0.5, 0.75, 1.0]),
        )
        if family == "fixed" and rng.random() < 0.25:
            settings["tap"] = rng.uniform(0.5, 1.45) / (1024 // m // B)
            if settings["tap"] >= 1:
                continue
        yield settings


def eligible(r):
    return bool(r["eps_static_waveform"] < 0.015 and r["field_residue_upper"] < 0.03)


def frontier(rows):
    front = []
    best = float("inf")
    for row in sorted(
        (r for r in rows if eligible(r)), key=lambda r: (r["area_mm2"], r["screen_fj_mac"])
    ):
        if row["screen_fj_mac"] < best - 0.001:
            front.append(row)
            best = row["screen_fj_mac"]
    return front


def main(sample, seed):
    rng = random.Random(seed)
    start = time.monotonic()
    report = {}
    for m in (64, 32):
        for card in ("low", "component"):
            for half in (False, True):
                ref = evaluate(128, card=card)["mean_inverse_input_power"]
                rows = []
                invalid = 0
                for cfg in grid(m, card, half, rng, sample):
                    try:
                        rows.append(summarize(cfg, ref))
                    except ValueError as err:
                        if "Loop too short" not in str(err):
                            raise
                        invalid += 1
                byfamily = {}
                for key in ("tree", "fixed", "variable", "fiber_arms", "fiber_tree"):
                    subset = [r for r in rows if r["spec"]["family"] == key and eligible(r)]
                    byfamily[key] = {}
                    for tag, score in (
                        ("energy", lambda x: x["screen_fj_mac"]),
                        ("area", lambda x: x["area_mm2"]),
                        ("at_180ps", lambda x: x["screen_fj_mac"] + 0.025 * x["area_mm2"]),
                    ):
                        use = (
                            [r for r in subset if r["spec"]["slot_ps"] == 180]
                            if tag == "at_180ps"
                            else subset
                        )
                        if use:
                            byfamily[key][tag] = min(use, key=score)
                fr = frontier(rows)
                report[f"m{m}-{card}-half{int(half)}"] = dict(
                    evaluated=len(rows),
                    eligible=sum(map(eligible, rows)),
                    too_short=invalid,
                    reference_inverse_power=ref,
                    best_by_family=byfamily,
                    pareto=fr,
                )
    out = dict(
        seed=seed,
        random_draws_per_grid=sample,
        frozen_weight_fj=MATRIX,
        nonweight_fj_held_fixed=OTHER,
        search_elapsed_s=time.monotonic() - start,
        qualification="Input-only ranking. Passive loss, 50-ohm drive at 65% efficiency, room for guide/coupler access, nominal geometry. Additional data ports and physical fiber counted where used. Full-system area/error/energy requires output and nonlinear replay.",
        cases=report,
    )
    tmp = HERE / "input_search.json.tmp"
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
    tmp.replace(HERE / "input_search.json")
    print(
        "input search",
        sum(q["evaluated"] for q in report.values()),
        "valid geometries in",
        out["search_elapsed_s"],
        "s",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=903156)
    args = parser.parse_args()
    main(args.sample, args.seed)
