"""Price optical layouts and compare native matrix size and throughput at fixed areas."""

from functools import lru_cache
from decimal import Decimal
import json
from math import ceil, isclose, isfinite
from numbers import Integral
from pathlib import Path
import sys


DEFAULT_AREA_BUDGETS_MM2 = (50.0, 100.0)
ARCHIVE = Path(__file__).resolve().parents[1] / "results" / "multiplier-3h"
FOURIER = ARCHIVE / "post-window-width"


def area_status(total_mm2=None, lower_bound_mm2=None):
    """Report evidence completeness independently of the size of the design."""
    for value in (total_mm2, lower_bound_mm2):
        if value is not None and (not isfinite(value) or value < 0):
            raise ValueError("Area must be a finite nonnegative quantity in mm²")
    if total_mm2 is None:
        return "unverified"
    if total_mm2 <= 0 or (lower_bound_mm2 is not None and lower_bound_mm2 > total_mm2):
        raise ValueError("The complete nominal area must be positive and cover all counted components")
    return "estimated"


def _area_budgets(values):
    budgets = tuple(values)
    if (not budgets or any(isinstance(b, bool) or not isfinite(b) or b <= 0 for b in budgets)
            or len(set(budgets)) != len(budgets)):
        raise ValueError("Area budgets must be distinct positive finite numbers")
    return budgets


def matrix_capacity_by_budget(candidates, budgets_mm2=DEFAULT_AREA_BUDGETS_MM2):
    """Largest sampled arbitrary square map per single layout, grouped by area evidence.

    Callers supply candidates with a supported full-width compiler and applicable
    workload checks. A complete_layout uses an estimated footprint. A site_floor_only
    winner may cease to fit when its remaining hardware is priced. Missing area
    establishes neither. Ties prefer the smaller layout, then the faster vector rate.
    """
    results = [dict(budget_mm2=b, complete_layout=None, site_floor_only=None) for b in _area_budgets(budgets_mm2)]

    def priority(row):
        return row["width"], -row["area_mm2"], row.get("rate_gvec_s") or 0.

    for row in candidates:
        width, area, complete = row["width"], row["area_mm2"], row["area_complete"]
        if isinstance(width, bool) or not isinstance(width, Integral) or width < 1:
            raise ValueError("Native matrix width must be a positive integer")
        if not isinstance(complete, bool):
            raise ValueError("Specify whether the footprint includes the complete layout")
        if area is None:
            continue
        if isinstance(area, bool) or not isfinite(area) or area <= 0:
            raise ValueError("Single-layout area must be finite and positive or unknown")
        rate = row.get("rate_gvec_s")
        if rate is not None and (not isfinite(rate) or rate <= 0):
            raise ValueError("Supplied vector rate must be finite and positive")
        evidence = "complete_layout" if complete else "site_floor_only"
        for result in results:
            current = result[evidence]
            if area <= result["budget_mm2"] and (current is None or priority(row) > priority(current)):
                result[evidence] = dict(row, independent_coefficients=int(width)**2)
    return results


def fixed_area_metrics(useful_macs_per_vector, rate_gvec_s, area_mm2, *,
                       budgets_mm2=DEFAULT_AREA_BUDGETS_MM2, area_complete=True):
    """Return useful real TOPS and whole-copy array capacity at each area budget.

    A MAC contributes two operations. Rate is the sustained rate of complete vectors.
    Replicas process independent vectors with independently provisioned ports.
    When only a site-area lower bound is supplied, the density and packed
    capacity are upper bounds. Unknown area leaves all packing metrics unknown.
    """
    if (isinstance(useful_macs_per_vector, bool) or not isinstance(useful_macs_per_vector, Integral)
            or useful_macs_per_vector < 1):
        raise ValueError("Useful MACs per vector must be a positive integer")
    if not isfinite(rate_gvec_s) or rate_gvec_s <= 0:
        raise ValueError("Rate must be positive and finite")
    if area_mm2 is not None and (not isfinite(area_mm2) or area_mm2 <= 0):
        raise ValueError("Area must be positive and finite or unknown")
    budgets = _area_budgets(budgets_mm2)
    tops = 2 * int(useful_macs_per_vector) * rate_gvec_s / 1000
    capacity = []
    # Evaluate integer boundaries in the decimal units used for the ledger.
    area = Decimal(str(area_mm2)) if area_mm2 is not None else None
    for budget in budgets:
        allocation = Decimal(str(budget))
        copies = int(allocation // area) if area is not None else None
        aggregate = copies * tops if copies is not None else None
        capacity.append(dict(budget_mm2=budget, copies=copies, useful_tops=aggregate,
                             useful_tops_per_budget_mm2=aggregate / budget if aggregate is not None else None,
                             unused_mm2=float(allocation - copies * area) if copies is not None else None))
    basis = "unknown_area" if area_mm2 is None else ("estimated" if area_complete else "optimistic_upper_bound")
    return dict(useful_tops=tops, useful_tops_per_mm2=tops / area_mm2 if area_mm2 is not None else None,
                density_basis=basis,
                area_complete=bool(area_complete and area_mm2 is not None), fixed_area=capacity)


def density_objectives(metrics):
    """Quantities to minimize for a fixed set of area budgets and one evidence class."""
    return (-metrics["useful_tops_per_mm2"],
            *(-point["useful_tops_per_budget_mm2"] for point in metrics["fixed_area"]))


def assess_floorplan(footprint):
    """Classify an explicitly complete optical layout after reconciling its site ledger.

    Callers establish topology completeness before using this function. The
    numerical reconciliation is not a layout, loss or throughput verification.
    """
    components = {}
    for section, aggregate in (("devices", "device_sites_mm2"), ("passive_delays", "passive_delay_sites_mm2")):
        rows = footprint[section]
        if not rows and section == "devices":
            raise ValueError("A complete floorplan must itemize its devices")
        areas = [r["all_sites_mm2"] for r in rows.values()]
        if any(not isfinite(v) or v < 0 for v in areas):
            raise ValueError(f"Invalid {section} site allocation")
        booked = footprint[aggregate]
        if not isclose(sum(areas), booked, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(f"{section} itemized areas do not reconcile")
        components[aggregate] = booked
    routing = footprint["access_routing_and_separation_mm2"]
    if not isfinite(routing) or routing < 0:
        raise ValueError("Invalid routing and separation allowance")
    components["access_routing_and_separation_mm2"] = routing
    total = footprint["photonic_allocation_including_bare_gain_dies_mm2"]
    if not isclose(sum(components.values()), total, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("Devices, delays and routing do not reconcile to total footprint")
    return dict(area_mm2=total, area_lower_bound_mm2=None, area_status=area_status(total),
                area_basis="nominal_component_floorplan", area_complete=True, **components)


@lru_cache(maxsize=1)
def site_prices():
    """Nominal per-site areas from the archived Fourier component ledger."""
    layout = json.loads((FOURIER / "fourier64-footprint.json").read_text())["floorplans"]["nominal"]["devices"]
    return {name: row["site_mm2_each"] for name, row in layout.items()}


def estimate_trial_area(result, *, include_ledger=False):
    """Partial nominal device-area bound for the archived numerical screen adapters.

    Sum only distinct physical sites with an applicable geometry proxy. Upstream
    input modulation, per-tooth pump controls, receiver/write chains with no
    matching geometry, delay reservations and routing are excluded. In particular
    a PPLN active section cannot price an unspecified Kerr FWM interaction length.
    """
    parts = result.get("parts", {})
    prices = site_prices()
    counts = {}

    def count(family, names):
        count_value = sum(parts.get(name, 0) for name in names)
        if count_value:
            if not isinstance(count_value, Integral) or count_value < 0:
                raise ValueError(f"Invalid physical part count for {family}")
            counts[family] = int(count_value)

    architecture = str(result.get("architecture", "")).lower()
    if ("sfg" in architecture or "dfg" in architecture or "hankel" in architecture
            or "single circular" in architecture) and "fwm" not in architecture:
        # The top-level guide count and the component ledger describe the same sites.
        guide_key = "nonlinear_guides" if "nonlinear_guides" in parts else "guides"
        count("ppln", (guide_key,))
    count("eo_gate_including_guard_and_register_selectors", (
        "routing_switches", "data_switches", "idler_recirculation_switches",
        "time_demux_binary_switches", "read_bank_binary_switches", "input_and_dump_switches"))
    count("gain_die", ("optical_restoring_amplifiers", "output_amplifiers_min_20db", "mid_amplifiers",
                       "output_comb_amplifiers"))
    count("mode_and_band_filter", ("pump_rejection_filters", "idler_band_filters"))
    count("local_couplers", ("input_splitters", "data_splitters", "quadrature_signal_splitters",
                             "output_accumulator_couplers", "temporal_mode_mesh_couplers"))
    area_by_type = {family: count_value * prices[family] for family, count_value in counts.items()}
    subtotal = sum(area_by_type.values()) if area_by_type else None
    record = dict(area_mm2=None, area_lower_bound_mm2=subtotal, area_status=area_status(None, subtotal),
                  area_complete=False, area_basis="nominal_priced_device_subset")
    if include_ledger:
        record.update(area_counts=counts, area_sites_mm2=area_by_type,
                      omitted_scope="Unpriced devices, delay length and routing. Complete optical layout unverified.")
    return record


@lru_cache(maxsize=1)
def _fourier_models():
    for directory in (FOURIER, ARCHIVE / "semantic" / "sfg"):
        if str(directory) not in sys.path:
            sys.path.insert(0, str(directory))
    from fourier64_footprint import GEOMETRIES, floorplan
    from interleaved_loops import clearance_calendar
    return clearance_calendar, floorplan, GEOMETRIES["nominal"]


@lru_cache(maxsize=512)
def _fourier_timing(width, branches, issue_ps, dfg_visits):
    calendar, _, _ = _fourier_models()
    visits = width // branches
    advance = 40.0 / width  # audited 25 GHz design
    core = calendar(visits, 40.0 + (visits - 1) * advance, 12.0, period=issue_ps)
    terminal = calendar(dfg_visits, 40.0, 12.0, period=issue_ps)
    span = terminal["delay_ps"]
    copies = max(1, ceil(span / issue_ps))
    return dict(width=width, branches=branches, issue_ps=issue_ps, weight_slots_per_branch=visits,
                allow_idler_advance_ps=advance, sfg_lap_ps=core["roundtrip_ps"],
                dfg_lap_ps=terminal["roundtrip_ps"], dfg_last_to_next_first_ps=copies * issue_ps - span,
                dfg_pump_histories=copies, sfg_slack_ps=core["net_slack_ps"],
                dfg_slack_ps=terminal["net_slack_ps"])


def fourier_area(width, branches, issue_ps, dfg_visits=5, resident_weights=True, *, include_ledger=False):
    """Nominal 25 GHz full-width single-idler-band Fourier stage at the stated calendar.

    The topology uses one SFG per branch, all timed phase-register switches and
    the shared folded DFG readout, including its two pump rails. Extra lanes,
    route sharing or an unfolded readout require a different component ledger.
    """
    if not all(isinstance(v, Integral) and v > 0 for v in (width, branches, dfg_visits)):
        raise ValueError("Width, branches and read visits must be positive integers")
    if width % branches or not isfinite(issue_ps) or issue_ps <= 0:
        raise ValueError("An integral number of masks per branch and a positive issue period are required")
    _, floorplan, nominal = _fourier_models()
    timing = _fourier_timing(width, branches, issue_ps, dfg_visits)
    ledger = floorplan(timing, nominal, resident_weights=resident_weights)
    record = assess_floorplan(ledger)
    record["area_basis"] = "nominal_archived_fourier_layout"
    if include_ledger:
        record.update(floorplan=ledger, area_timing=dict(timing))
    return record
