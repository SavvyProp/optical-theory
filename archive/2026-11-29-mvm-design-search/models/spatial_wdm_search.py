"""Search native spatial × frequency DFG rings with stationary optical output accumulators.

The native coordinate m*K+j is tooth j on waveguide m at BOTH ports. The
small-signal calculation is anti-linear on the complex field and implements an
arbitrary real matrix on signed-real input. It includes all generated idlers.
Energy, loaded precision and a routed footprint require a separate experiment.
"""
import argparse
import json
import os
from functools import lru_cache
from itertools import product
from math import isfinite, log10
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from multiplier_area import DEFAULT_AREA_BUDGETS_MM2, fixed_area_metrics, matrix_capacity_by_budget, site_prices


FAMILY = "spatial-wdm-dfg-ring"
SOURCE = "results/multiplier-3h/post-window-width/fourier64-footprint.json"


def _validate_port(width, spatial_modes, teeth_per_mode, parallel_guides):
    if any(type(v) is not int or v < 1 for v in
           (width, spatial_modes, teeth_per_mode, parallel_guides)):
        raise ValueError("Width, spatial modes, teeth and parallel guides must be positive integers")
    if width != spatial_modes * teeth_per_mode or teeth_per_mode < 2:
        raise ValueError("Each native mode needs at least two teeth and width must equal modes × teeth")
    if teeth_per_mode % parallel_guides:
        raise ValueError("Parallel guides per output mode must divide teeth per native mode")


def _transfer(weights, modes, parallel):
    """Return all raw difference-frequency fields, each column from one basis input."""
    n = len(weights)
    k = n // modes
    teeth = np.arange(k)
    pump = np.arange(2 * k - 1)
    output_for_pump = pump[:, None] - teeth
    native = (output_for_pump >= 0) & (output_for_pump < k)
    raw = np.arange(1 - k, 2 * k - 1)
    addresses = raw[:, None] + teeth
    allowed = (addresses >= 0) & (addresses < len(pump))
    phase = np.exp(2j * np.pi * np.outer(teeth, teeth) / k)
    transfer = np.zeros((modes, len(raw), n), complex)
    for visit in range(modes):
        for out in range(modes):
            source = (out - visit) % modes
            cols = slice(source * k, (source + 1) * k)
            target = weights[out * k:(out + 1) * k, cols]
            padded = np.where(native, target[output_for_pump.clip(0, k - 1), teeth], 0.)
            # Passive 1:P input fanout and P:1 output sum give 1/P net field.
            # Each branch samples orders b, b+P, ... using a common cyclic delay.
            masks = (parallel / k) * np.fft.fft(padded, axis=1)
            response = np.zeros_like(masks)
            for b in range(parallel):
                response += masks[:, b::parallel] @ phase[b::parallel] / parallel
            transfer[out, :, cols] = np.where(
                allowed, response[addresses.clip(0, len(pump) - 1), teeth], 0.)
    return transfer


def _apply_to_full_spectrum(transfer, inputs_per_mode):
    """Apply a raw-tooth DFG to complex native AND exterior inputs without projection."""
    spatial_modes, _, n = transfer.shape
    k = n // spatial_modes
    # A first-stage tooth j+d*K experiences the same Fourier phase as j, then
    # produces idler u-j-d*K. Include both exterior bands in the second stage.
    cascade = np.zeros((spatial_modes, 5 * k - 4, inputs_per_mode.shape[2]), complex)
    flat = transfer.reshape(-1, n)
    for band in (-1, 0, 1):
        lo, hi = max(0, 1-k-band*k), min(k, 2*k-1-band*k)
        inputs = np.zeros((spatial_modes, k, inputs_per_mode.shape[2]), complex)
        inputs[:, lo:hi] = inputs_per_mode[:, k-1+band*k+lo:k-1+band*k+hi]
        converted = (flat @ inputs.reshape(n, -1).conj()).reshape(spatial_modes, transfer.shape[1], -1)
        # Outer spectral bins with zero amplitude fall outside the physical range.
        start = k - 1 - band * k
        dest_lo, dest_hi = max(0, start), min(cascade.shape[1], start + transfer.shape[1])
        cascade[:, dest_lo:dest_hi] += converted[:, dest_lo-start:dest_hi-start]
    return cascade


def compare_on_targets(first, second, spatial_modes, parallel_guides=1):
    """Test every basis field, then propagate the entire first comb through stage two."""
    first, second = np.asarray(first), np.asarray(second)
    if first.ndim != 2 or first.shape[0] != first.shape[1] or second.shape != first.shape:
        raise ValueError("Supply two square matrices with the same width")
    if np.iscomplexobj(first) or np.iscomplexobj(second):
        raise ValueError("This DFG family targets signed-real matrices")
    if type(spatial_modes) is not int or spatial_modes < 1:
        raise ValueError("Use a positive integer count of spatial modes")
    n = len(first)
    k = n // spatial_modes
    _validate_port(n, spatial_modes, k, parallel_guides)
    a = _transfer(first, spatial_modes, parallel_guides)
    b = _transfer(second, spatial_modes, parallel_guides)
    native = slice(k - 1, 2 * k - 1)
    single_errors = []
    exterior = 0.
    for raw, matrix in ((a, first), (b, second)):
        expected = np.zeros_like(raw)
        expected[:, native] = matrix.reshape(spatial_modes, k, n)
        single_errors.append(np.linalg.norm(raw - expected) / (np.linalg.norm(matrix) or 1.))
        exterior = max(exterior, abs(raw[:, :k-1]).max(), abs(raw[:, 2*k-1:]).max())

    cascade = _apply_to_full_spectrum(b, a)
    expected = np.zeros_like(cascade)
    product_matrix = second @ first
    expected[:, 2*k-2:3*k-2] = product_matrix.reshape(spatial_modes, k, n)
    error = float(np.linalg.norm(cascade - expected) / (np.linalg.norm(product_matrix) or 1.))
    single = float(max(single_errors))
    return dict(single_stage_relative_error=single, cascade_relative_error=error,
                exterior_max_abs=float(exterior), complex_field_pass=max(single, error) < 1e-10)


@lru_cache(maxsize=8)
def _target_pair(width, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, width]))
    pair = rng.normal(size=(2, width, width))
    return pair / np.linalg.norm(pair, axis=2, keepdims=True)


def _optical_sites(modes, parallel):
    guides = modes * parallel
    couplers = 2 * modes * (parallel - 1)
    # Prices are the archived nominal optical-site rectangles. Register gates
    # include signal exchange, idler exchange and cyclic signal time shifting.
    counts = dict(ppln=guides, triplexer=2*guides,
                  eo_gate_including_guard_and_register_selectors=4*guides,
                  carrier_trim=2*guides, local_couplers=couplers,
                  mode_and_band_filter=modes, gain_die=modes)
    prices = site_prices()
    ledger = {name: dict(count=count, mm2_each=prices[name], mm2=count*prices[name])
              for name, count in counts.items()}
    return dict(area_lower_bound_mm2=sum(v["mm2"] for v in ledger.values()),
                area_mm2=None, area_complete=False, source=SOURCE, components=ledger,
                unpriced=["signal/idler storage delays and their guards", "inter-mode links and exclusive routing",
                          "pump fiber interfaces", "additional mode filters or control devices required in layout"])


def screen_native_port(width, spatial_modes, teeth_per_mode, *, seed=20261128,
                       tooth_cap=256, pitch_ghz=25., span_thz=6.5, parallel_guides=1,
                       budgets_mm2=DEFAULT_AREA_BUDGETS_MM2, slot_ps=200.):
    """Screen a complete logical WDM/spatial interface and conditional hardware schedule."""
    m, k, p = spatial_modes, teeth_per_mode, parallel_guides
    _validate_port(width, m, k, p)
    if type(seed) is not int or seed < 0 or type(tooth_cap) is not int or tooth_cap < 1:
        raise ValueError("Use a nonnegative seed and a positive integer pump-tooth cap")
    if any(not isfinite(v) or v <= 0 for v in (pitch_ghz, span_thz, slot_ps)):
        raise ValueError("Pitch, aperture and slot time must be positive and finite")
    # One pulse occupies one tooth period. A 12 ps guard follows the archive
    # calibration schedule. Larger ports still need actual delay/flight closures.
    packet_ps = 1000 / pitch_ghz
    schedule_fits = slot_ps >= packet_ps + 12.
    exchange = int(m > 1)
    mixing_slots = m * (k // p)
    slots = mixing_slots + exchange * m + 1
    clock = 1000 / (slots * slot_ps)
    schedule = dict(slot_ps=slot_ps, packet_ps=packet_ps, guard_ps=12.,
                    packet_and_guard_fit=schedule_fits,
                    nonlinear_visits_per_guide=mixing_slots,
                    spatial_exchange_slots=exchange*m, final_clear_slots=1,
                    issue_period_ps=slots*slot_ps, rate_gvec_s=clock if schedule_fits else None,
                    throughput_evidence="conditional nonoverlapping schedule with one input vector in flight")
    sites = _optical_sites(m, p)
    density = None if not schedule_fits else fixed_area_metrics(
        width**2, clock, sites["area_lower_bound_mm2"], budgets_mm2=budgets_mm2, area_complete=False)
    teeth = 2*k - 1
    pump_span = (teeth - 1) * pitch_ghz / 1000.
    checks = compare_on_targets(*_target_pair(width, seed), m, p)
    native_port = dict(width=width, spatial_modes=m, teeth_per_mode=k, pitch_ghz=pitch_ghz,
                       coordinate_order="coordinate m*K+j, tooth j on physical waveguide m",
                       comb="identical contiguous carrier grid and signed-real phase on every waveguide",
                       handoff="same waveguide order, tooth order, polarization, unit field and packet envelope "
                               "up to common latency in the ideal screen",
                       pulse_period_ps=packet_ps, output_uses_identical_encoding=True)
    return dict(experiment=FAMILY, status="screened", width=width, native_port=native_port,
                parallel_guides=p, pump_teeth=teeth, pump_span_thz=pump_span,
                raw_idler_teeth_per_mode=3*k-2, pump_frequency_union_teeth=teeth,
                simultaneous_independent_pump_spectra=m*p, installed_guide_frequency_pairs=m*p*teeth,
                within_pump_budget=teeth <= tooth_cap and pump_span <= span_thz + 1e-12,
                schedule=schedule, useful_real_macs_per_vector=width**2, schedule_guide_transits=m*m*k,
                useful_macs_per_guide_transit=k, area=sites, density=density,
                parts=dict(nonlinear_guides=m*p, signal_registers=m*p, idler_registers=m*p,
                           distinct_native_input_ports=m, distinct_native_output_ports=m,
                           output_restoring_amplifiers=m, offchip_pump_returns=m*p,
                           onchip_pump_fiber_interfaces=2*m*p, passive_tree_couplers=2*m*(p-1),
                           spatial_ring_hops_per_exchange=m*p if m > 1 else 0),
                scaling=dict(site_count_law="O(M*P) plus routing and delay length",
                             fixed_K_fixed_P_increasing_M="linear in N; fails sublinear part-count objective",
                             fixed_M_fixed_P_increasing_K="fixed counted sites; pump span and visits increase",
                             balanced_M_and_K_fixed_P="O(sqrt(N)) counted sites; pump span and visits increase"),
                energy_fj_per_mac=None, loaded_field_rms=None, loaded_gain_db=None,
                passive_split_plus_combine_compensation_db=20*log10(p),
                normalized_program_squared_norm_per_matrix_squared_norm=p**2 / k,
                evidence="Ideal weak DFG with periodic signal ramps; all basis fields and exterior idlers enter stage two. "
                         "Conditional rate and density assume synchronized mode exchange. "
                         "Loss, gain, nonlinear depletion, phase errors, clocks and pump recovery have no loaded budget.",
                **checks)


def _publish(path, result, *, if_absent=False):
    """Publish complete JSON in the destination directory, optionally preserving a concurrent winner."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            if if_absent:
                try:
                    os.link(temporary, path)
                except FileExistsError:
                    pass
            else:
                os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def spatial_matrix_capacity(rows, budgets_mm2=DEFAULT_AREA_BUDGETS_MM2):
    """Find the widest sampled arbitrary dense port one ring can serve in each area."""
    candidates = []
    for i, row in enumerate(rows):
        schedule = row["schedule"]
        if not (row["complex_field_pass"] and row["within_pump_budget"] and schedule["packet_and_guard_fit"]):
            continue
        port, area = row["native_port"], row["area"]
        one_layout = area["area_mm2"] if area["area_complete"] else area["area_lower_bound_mm2"]
        candidates.append(dict(row_index=i, width=row["width"], area_mm2=one_layout,
                               area_complete=area["area_complete"], rate_gvec_s=schedule["rate_gvec_s"],
                               spatial_modes=port["spatial_modes"], teeth_per_mode=port["teeth_per_mode"],
                               parallel_guides=row["parallel_guides"], pump_teeth=row["pump_teeth"],
                               evidence="Ideal signed-real dense compiler and two-stage field check; conditional issue rate."))
    return matrix_capacity_by_budget(candidates, budgets_mm2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--teeth", type=int, nargs="+", default=[8, 16, 32, 64])
    parser.add_argument("--widths", type=int, nargs="+",
                        help="Only evaluate allocations with these total native widths (default: all products)")
    parser.add_argument("--parallel-guides", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--budgets-mm2", type=float, nargs="+", default=DEFAULT_AREA_BUDGETS_MM2)
    parser.add_argument("--slot-ps", type=float, default=200.)
    parser.add_argument("--pitch-ghz", type=float, default=25.)
    parser.add_argument("--tooth-cap", type=int, default=256)
    parser.add_argument("--span-thz", type=float, default=6.5)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--if-absent", action="store_true", help="Preserve any existing output")
    args = parser.parse_args()
    if args.if_absent and args.output is None:
        parser.error("--if-absent requires --output")
    if args.if_absent and args.output.exists():
        return
    if min(args.modes) < 1 or min(args.teeth) < 2 or min(args.parallel_guides) < 1:
        parser.error("Use positive spatial and guide counts and at least two teeth per mode")
    widths = set(args.widths) if args.widths else None
    if widths is not None:
        available = {m * k for m in args.modes for k in args.teeth if any(k % p == 0 for p in args.parallel_guides)}
        missing = sorted(widths - available)
        if missing:
            parser.error(f"No compatible mode, tooth and guide allocation for widths {missing}")
    rows = [screen_native_port(m*k, m, k, parallel_guides=p, budgets_mm2=args.budgets_mm2,
                               seed=args.seed, slot_ps=args.slot_ps, pitch_ghz=args.pitch_ghz,
                               tooth_cap=args.tooth_cap, span_thz=args.span_thz)
            for m, k, p in product(dict.fromkeys(args.modes), dict.fromkeys(args.teeth),
                                   dict.fromkeys(args.parallel_guides)) if k % p == 0 and (not widths or m*k in widths)]
    if not rows:
        parser.error("No supplied parallel-guide count divides any supplied tooth count")
    # Compare only optically admissible rows; hold unverified energy and routed area open.
    valid = [i for i, r in enumerate(rows) if r["within_pump_budget"] and r["density"] and r["complex_field_pass"]]
    frontiers = []
    for j, budget in enumerate(args.budgets_mm2):
        ranked = sorted(valid, key=lambda i: (
            rows[i]["density"]["fixed_area"][j]["useful_tops_per_budget_mm2"],
            rows[i]["density"]["useful_tops_per_mm2"]), reverse=True)
        frontiers.append(dict(budget_mm2=budget, ranked_row_indices=ranked))
    result = dict(experiment=FAMILY, seed=args.seed, area_evidence="optimistic priced-site bound",
                  rows=rows, fixed_area_rankings=frontiers,
                  largest_native_matrix_by_area=spatial_matrix_capacity(rows, args.budgets_mm2),
                  ranked_by_useful_tops_per_mm2=sorted(valid, key=lambda i: rows[i]["density"]["useful_tops_per_mm2"],
                                                    reverse=True))
    if args.output:
        _publish(args.output, result, if_absent=args.if_absent)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
