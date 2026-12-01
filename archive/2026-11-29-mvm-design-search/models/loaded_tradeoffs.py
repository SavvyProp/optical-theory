"""Nominate optical MVM operating points using their measured gain deficit and field error."""
from collections import defaultdict
from math import isfinite
from multiplier_area import DEFAULT_AREA_BUDGETS_MM2, density_objectives, fixed_area_metrics, matrix_capacity_by_budget


def widest_geometry_pools(choices, budgets):
    """Collect every feasible calendar at the largest sampled native width per area budget."""
    pools = []
    for budget in budgets:
        fits = [design for design, area in choices if area["area_complete"] and area["area_mm2"] <= budget]
        if fits:
            width = max(design.width for design in fits)
            pools.append([design for design in fits if design.width == width])
    return pools


def capacity_nominees(rows, budgets=DEFAULT_AREA_BUDGETS_MM2):
    """Retain widest loaded circuits, both overall and at the sampled gain/RMS targets."""
    points = [dict(width=r["config"]["width"], area_mm2=r["area_mm2"], area_complete=True,
                   rate_gvec_s=r["rate_gvec_s"], index=i)
              for i, r in enumerate(rows) if r.get("area_complete")]
    # On an identical calendar try the best measured setting first.
    points.sort(key=lambda p: (not rows[p["index"]]["fits_sampled_targets"],
                               rows[p["index"]]["two_stage_relative_field_rms"],
                               rows[p["index"]]["energy_fj_mac_worst_stage"]))
    selected = {}
    for subset in (points, [p for p in points if rows[p["index"]]["fits_sampled_targets"]]):
        for report in matrix_capacity_by_budget(subset, budgets):
            winner = report["complete_layout"]
            if winner is not None:
                r = rows[winner["index"]]
                selected[r["id"]] = r
    return list(selected.values())


def nondominated(rows, objectives):
    """Return one representative of each Pareto-optimal point, minimizing all objectives."""
    front = []
    for row in rows:
        values = objectives(row)
        if not all(isfinite(value) for value in values):
            continue
        if any(all(x <= y for x, y in zip(prior, values)) for prior, _ in front):
            continue
        front = [(prior, item) for prior, item in front
                 if not all(x <= y for x, y in zip(values, prior))]
        front.append((values, row))
    return [row for _, row in front]


def loaded_objectives(row):
    metrics = row if "fixed_area" in row else fixed_area_metrics(
        row["config"]["width"] ** 2, row["rate_gvec_s"], row["area_mm2"])
    return (row["energy_fj_mac_worst_stage"], row["two_stage_relative_field_rms"],
            max(0., -row["minimum_projection_gain_db"]), *density_objectives(metrics))


def review_front(rows):
    """A gain shortfall and an RMS miss stay visible at their measured magnitudes."""
    groups = defaultdict(list)
    for row in rows:
        if row.get("area_complete"):
            c = row["config"]
            key = (c["width"], c["resident"], c["slope"], row["kind"],
                   row.get("holdout"), row.get("heldout_probe_profile"), row.get("calls"))
            groups[key].append(row)
    return [r for group in groups.values() for r in nondominated(group, loaded_objectives)]
