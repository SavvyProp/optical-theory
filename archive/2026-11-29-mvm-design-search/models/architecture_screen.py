"""Small, full-width optical field screens for proposing MVM architectures.

Algebra uses logical tooth order and unit gain. Loaded native-port power gain
is evaluated separately from any supplied component or measurement budgets.
"""

from math import isclose, isfinite

import numpy as np

from hankel_fourier_sum import basis_transfer, compile_slots
from multiplier_area import (DEFAULT_AREA_BUDGETS_MM2, area_status, assess_floorplan, fixed_area_metrics,
                             matrix_capacity_by_budget)
from native_gain import assess_native_gain, validate_gain_budgets


STORED_CIRCULAR = "circulant-stored-field-optical-fold"
GROUPED_CIRCULAR = "circulant-parallel-stored-fields"
SPATIAL_EXPERIMENT = "spatial-wdm-dfg-ring"
EXPERIMENTS = ("hankel-half", "hankel-full", "circulant-full-optical-fold",
               STORED_CIRCULAR, GROUPED_CIRCULAR, SPATIAL_EXPERIMENT)
FIELD_TOLERANCE = 1e-10


def _cyclic_transfer(weights):
    """Program N circular kernels and recover their full complex basis fields.

    For offset s define D[s,c] = W[(s+c) mod N,c]. The pump in slot m is
    the mth Fourier coefficient of D[s,:], times exp(i theta_m s).
    A registered output ramp exp(-i theta_m j) leaves exp(i theta_m(k-c))
    on term D[s,k] x[c]. Summing m selects k=c, including across the wrap.
    """
    n = len(weights)
    index = np.arange(n)
    diagonals = weights[(index[:, None] + index) % n, index]
    ramps = np.exp((2j * np.pi / n) * np.outer(index, index))
    pumps = (ramps @ diagonals.T) * ramps / n
    basis = np.eye(n)
    transfer = np.zeros((n, n), dtype=complex)
    for pump, output_ramp in zip(pumps, ramps.conj()):
        # np.convolve produces the 2N-1 physical SFG bins in ascending order.
        # Rows below index input basis vectors. The upper band has N-1 bins.
        bins = np.array([np.convolve(signal, pump) for signal in basis])
        folded = bins[:, :n].copy()
        folded[:, :-1] += bins[:, n:]
        transfer += output_ramp[:, None] * folded.T
    return transfer


def _field_transfer(experiment, weights):
    if experiment == GROUPED_CIRCULAR:
        from grouped_circular import transfer
        return transfer(weights)
    if experiment == STORED_CIRCULAR:
        from recirculating_circular import transfer
        return transfer(weights)
    if experiment == "circulant-full-optical-fold":
        return _cyclic_transfer(weights)
    masks, pumps = compile_slots(weights, real_output=experiment == "hankel-half")
    raw, _, _ = basis_transfer(masks, pumps)
    n = len(weights)
    return raw[n-1:2*n-1]


def _relative_error(measured, target):
    return float(np.linalg.norm(measured - target) / np.linalg.norm(target))


def compare_on_targets(experiment, first, second, *, native_port=None):
    """Compare both complete field operators on one specified pair of target matrices."""
    if experiment == SPATIAL_EXPERIMENT:
        from spatial_wdm_search import compare_on_targets as compare_spatial
        port = native_port or {}
        return compare_spatial(first, second, port.get("spatial_modes", 1), port.get("parallel_guides", 1))
    if experiment not in EXPERIMENTS or (native_port and native_port["spatial_modes"] > 1):
        raise ValueError("No matching optical propagation model for this experiment and native port")
    a = _field_transfer(experiment, first)
    b = _field_transfer(experiment, second)
    single = max(_relative_error(a, first), _relative_error(b, second))
    cascade = _relative_error(b @ a, second @ first)
    return dict(single_stage_relative_error=single, cascade_relative_error=cascade,
                complex_field_pass=max(single, cascade) <= FIELD_TOLERANCE)


def _check_width(experiment, n, seed, tooth_cap, pitch_ghz, span_thz):
    cyclic = experiment in ("circulant-full-optical-fold", STORED_CIRCULAR, GROUPED_CIRCULAR)
    if not cyclic and n % 2:
        return dict(width=n, status="unsupported-width",
                    reason="The archived masked-Hankel compiler accepts even widths.")

    teeth = n if cyclic else 2*n-1
    raw_teeth = 2*n-1 if cyclic else 3*n-2
    pump_span = (teeth-1)*pitch_ghz/1000.
    # A width's test matrices are independent of list order and candidate.
    rng = np.random.default_rng(np.random.SeedSequence([seed, n]))
    first, second = rng.normal(size=(2, n, n))
    first /= np.linalg.norm(first, axis=1, keepdims=True)
    second /= np.linalg.norm(second, axis=1, keepdims=True)
    visits = n//2 if experiment == "hankel-half" else n
    check = dict(width=n, status="screened", guide_visits=visits,
                pump_teeth=teeth, raw_idler_teeth=raw_teeth,
                raw_idler_span_thz=(raw_teeth-1)*pitch_ghz/1000.,
                pump_span_thz=pump_span,
                within_pump_budget=teeth <= tooth_cap and pump_span <= span_thz + 1e-12,
                **compare_on_targets(experiment, first, second))
    if experiment == GROUPED_CIRCULAR:
        from grouped_circular import operating_point
        check["operating_point"] = operating_point(n, pitch_ghz=pitch_ghz)
    elif experiment == STORED_CIRCULAR:
        from recirculating_circular import operating_point
        check["operating_point"] = operating_point(n, pitch_ghz=pitch_ghz)
    else:
        # Equal input division and passive coherent sum over independent visits.
        check["equal_split_and_combine_loss_db"] = float(10 * np.log10(visits**2 * (2 if cyclic else 1)))
    return check


def _swap_check(experiment):
    target = np.array([[0., 1.], [1., 0.]])
    transfer = _field_transfer(experiment, target)
    single = _relative_error(transfer, target)
    cascade = _relative_error(transfer @ transfer, np.eye(2))
    first_tooth = transfer[:, 0]
    twice = (transfer @ transfer)[:, 0]
    return dict(single_stage_relative_error=single, cascade_relative_error=cascade,
                first_stage_real=first_tooth.real.tolist(), first_stage_imag=first_tooth.imag.tolist(),
                second_stage_real=twice.real.tolist(), second_stage_imag=twice.imag.tolist(),
                complex_field_pass=max(single, cascade) <= FIELD_TOLERANCE)


def proposal_areas(records, experiment):
    """Reconcile each supplied on-stage layout and retain partial estimates as bounds."""
    if records is None:
        records = []
    if not isinstance(records, list):
        raise ValueError("area_budgets must be a list of optical footprint records")
    output = {}
    for row in records:
        if not isinstance(row, dict) or row.get("experiment") != experiment:
            raise ValueError("Each area budget must name the proposed experiment")
        n = row.get("width")
        rate = row.get("rate_gvec_s")
        source = row.get("source")
        if type(n) is not int or n < 2 or n in output:
            raise ValueError("Each area budget must specify a unique native width of at least two")
        if (type(rate) not in (int, float) or not isfinite(rate) or rate <= 0 or
                not isinstance(source, str) or not source.strip()):
            raise ValueError("Area budgets need a source and a positive finite rate_gvec_s")
        if ("footprint" in row) == ("area_lower_bound_mm2" in row):
            raise ValueError("Give one complete footprint or one area_lower_bound_mm2")
        if "footprint" in row:
            try:
                assessed = assess_floorplan(row["footprint"])
            except (KeyError, TypeError, AttributeError, OverflowError) as error:
                raise ValueError("Invalid itemized nominal optical footprint") from error
        else:
            bound = row["area_lower_bound_mm2"]
            if type(bound) not in (float, int):
                raise ValueError("area_lower_bound_mm2 must be numeric")
            assessed = dict(area_mm2=None, area_lower_bound_mm2=bound,
                            area_status=area_status(None, bound), area_complete=False)
        output[n] = dict(**assessed, rate_gvec_s=rate, source=source)
    return output


def proposal_ports(records, widths):
    """Resolve a width to its identical input/output mode-major WDM representation."""
    if records is None:
        return {n: dict(width=n, spatial_modes=1, teeth_per_mode=n) for n in widths}
    if not isinstance(records, list):
        raise ValueError("native_ports must list one port per sampled width")
    ports = {}
    required = {"width", "spatial_modes", "teeth_per_mode"}
    for row in records:
        if (not isinstance(row, dict) or not required <= row.keys()
                or row.keys() - required - {"parallel_guides"}):
            raise ValueError("Each native port needs width, spatial_modes and teeth_per_mode, with optional parallel_guides")
        if any(type(count) is not int or count < 1 for count in row.values()):
            raise ValueError("Native port counts must be positive integers")
        n, modes, teeth = row["width"], row["spatial_modes"], row["teeth_per_mode"]
        if n != modes*teeth or teeth < 2:
            raise ValueError("Each native WDM port needs width = spatial_modes × teeth_per_mode and at least two teeth per mode")
        if n in ports:
            raise ValueError(f"Duplicate native port at width {n}")
        ports[n] = row
    if set(ports) != set(widths):
        raise ValueError("Explicit native_ports must describe each requested width exactly once")
    return ports


def screen(experiment: str, widths: list[int], seed: int, tooth_cap: int, pitch_ghz: float,
           span_thz: float, gain_budgets=None, area_budgets=None, *, native_ports=None,
           budgets_mm2=DEFAULT_AREA_BUDGETS_MM2) -> dict:
    """Evaluate registered physics only. Unmodeled proposals remain available for review."""
    budgets = validate_gain_budgets([] if gain_budgets is None else gain_budgets)
    areas = proposal_areas(area_budgets, experiment)
    physical = dict(energy_fj_per_mac=None, optical_handoff_verified=False,
                    required_net_gain_db=0., meets_gain_budget_at_all_widths=False)
    if not widths or any(type(n) is not int or n < 2 for n in widths):
        raise ValueError("Use integer widths of two or more for the all-basis field screen.")
    if type(seed) is not int or seed < 0 or type(tooth_cap) is not int or tooth_cap < 1:
        raise ValueError("Use a nonnegative integer seed and a positive integer tooth cap.")
    if not all(isfinite(v) and v > 0 for v in (pitch_ghz, span_thz)):
        raise ValueError("Pump pitch in GHz and span limit in THz must be positive and finite.")
    ports = proposal_ports(native_ports, widths)
    if experiment not in EXPERIMENTS:
        return dict(experiment=experiment, status="unmodeled", widths=[], physical=physical,
                    native_ports=list(ports.values()), area_budgets_mm2=list(budgets_mm2),
                    largest_native_matrix_by_area=matrix_capacity_by_budget([], budgets_mm2),
                    passes_field_spectrum_and_gain=False, passes_field_spectrum_gain_and_area=False,
                    reason="No numerical propagation model is registered for this proposal.")
    spatial = experiment == SPATIAL_EXPERIMENT
    if spatial:
        for record in [*budgets, *(area_budgets or [])]:
            port = ports.get(record["width"])
            if (port is None or record.get("spatial_modes") != port["spatial_modes"]
                    or record.get("teeth_per_mode") != port["teeth_per_mode"]
                    or record.get("parallel_guides", 1) != port.get("parallel_guides", 1)):
                raise ValueError("Spatial gain and area budgets must specify the matching modes, teeth and guide allocation")
    checks = []
    for n in widths:
        port = ports[n]
        if spatial:
            from spatial_wdm_search import screen_native_port
            check = screen_native_port(n, port["spatial_modes"], port["teeth_per_mode"], seed=seed,
                                       tooth_cap=tooth_cap, pitch_ghz=pitch_ghz, span_thz=span_thz,
                                       parallel_guides=port.get("parallel_guides", 1), budgets_mm2=budgets_mm2)
        elif port["spatial_modes"] > 1 or "parallel_guides" in port:
            check = dict(width=n, status="unmodeled-port",
                         reason="The registered single-mode screen has no model for this port or guide allocation.")
        else:
            check = _check_width(experiment, n, seed, tooth_cap, pitch_ghz, span_thz)
        check.setdefault("native_port", port)
        checks.append(check)
    matrix_candidates = []
    for check in checks:
        check["native_gain"] = assess_native_gain(budgets, experiment, check["width"])
        check["optical_area"] = areas.get(check["width"], dict(
            area_status="unverified", area_complete=False, area_mm2=None, area_lower_bound_mm2=None))
        port_rate = check.get("schedule", {}).get("rate_gvec_s") if spatial else None
        gain_rate = check["native_gain"].get("rate_gvec_s")
        gain_at_rate = not spatial or (gain_rate is not None and port_rate is not None and
                                      isclose(port_rate, gain_rate, rel_tol=1e-9))
        check["loaded_gain_at_modeled_rate"] = bool(check["status"] == "screened"
                                                    and check["native_gain"]["meets_gain_budget"] and gain_at_rate)
        check["passes_field_spectrum_and_gain"] = bool(check.get("complex_field_pass")
            and check.get("within_pump_budget") and check["loaded_gain_at_modeled_rate"])
        area = check["optical_area"]
        if "rate_gvec_s" in area:
            counted_area = area["area_mm2"] if area["area_complete"] else area["area_lower_bound_mm2"]
            area["density"] = fixed_area_metrics(check["width"]**2, area["rate_gvec_s"], counted_area or None,
                                                 budgets_mm2=budgets_mm2, area_complete=area["area_complete"])
        check["passes_field_spectrum_gain_and_area"] = bool(
            check["passes_field_spectrum_and_gain"] and area["area_complete"]
            and gain_rate is not None and isclose(area["rate_gvec_s"], gain_rate, rel_tol=1e-9))
        if not (check["status"] == "screened" and check["complex_field_pass"] and check["within_pump_budget"]):
            continue
        if spatial and port_rate is None:
            continue
        layout = area
        layout_rate = area.get("rate_gvec_s")
        if spatial and (layout_rate is None or not isclose(layout_rate, port_rate, rel_tol=1e-9)):
            layout, layout_rate = check["area"], port_rate
        size = layout["area_mm2"] if layout["area_complete"] else layout["area_lower_bound_mm2"]
        if size:
            matrix_candidates.append(dict(width=check["width"], native_port=check["native_port"],
                area_mm2=size, area_complete=layout["area_complete"], rate_gvec_s=layout_rate,
                source=layout["source"], evidence="Ideal all-basis native transfer and two-stage field screen",
                loaded_gain_at_layout_rate=bool(check["loaded_gain_at_modeled_rate"] and gain_rate is not None
                                                and isclose(layout_rate, gain_rate, rel_tol=1e-9))))
    physical["meets_gain_budget_at_all_widths"] = all(c["loaded_gain_at_modeled_rate"] for c in checks)
    physical["assumptions"] = [
        "Weak linear SFG in the supplied weight field, with ideal phase and timing.",
        "The arithmetic test assumes ideal filtering, carrier alignment, tooth order and unit field gain. "
        "The separate gain check uses the stated loaded optical budget at each width.",
        "Full complex fields enter the next independent stage without a quadrature projection.",
    ]
    if spatial:
        physical["assumptions"] = [
            "Signed-real inputs on identical ordered spatial WDM ports; ideal coherent DFG field algebra.",
            "Rate and footprint from a scheduled component model. Port losses, crosstalk, control and "
            "loaded cascaded accuracy need matching physical evidence."
        ]
        physical["unpriced"] = "Complete calibrated multi-mode, multi-tooth electrical energy and loaded waveform."
    elif experiment == GROUPED_CIRCULAR:
        physical["unpriced"] = (
            "Branch-specific phase and timing registration, active weight preparation, "
            "optical routing, frequency translation, loaded gain and saturation."
        )
    elif experiment == STORED_CIRCULAR:
        from recirculating_circular import width_sweep
        physical["native_width_sweep"] = width_sweep(tooth_cap, pitch_ghz, span_thz)
        physical["unpriced"] = (
            "Usable conversion and phase registration with both combs circulating, "
            "loaded amplifier gain, bandwidth and linear output limit, switching, "
            "frequency translation, optical controls, and the complete wall-plug ledger."
        )
    elif experiment == "circulant-full-optical-fold":
        physical["unpriced"] = (
            "Optical translation of the upper idler band by N tooth spacings, registered "
            "two-band and temporal combining, input distribution, output-band translation, "
            "gain, loss, phase errors and noise. A passive symmetric two-band fold gives "
            "1/sqrt(2) of the algebraic field sum and an N-way passive combiner gives 1/sqrt(N)."
        )
    else:
        physical["unpriced"] = (
            "Input distribution, phase-registered temporal summation, output-band "
            "translation, gain, loss, phase errors and noise."
        )
    # The two-tooth legacy sanity check is defined on one spatial mode. The
    # spatial screen uses the complete requested port's all-basis two-stage test.
    swap = _swap_check(experiment) if not spatial and any(c["status"] == "screened" for c in checks) else None
    swap_pass = swap is None or swap["complex_field_pass"]
    return dict(experiment=experiment, status="unmodeled" if all(c["status"] == "unmodeled-port" for c in checks) else "screened",
                seed=seed, field_tolerance=FIELD_TOLERANCE, area_budgets_mm2=list(budgets_mm2),
                largest_native_matrix_by_area=matrix_capacity_by_budget(matrix_candidates if swap_pass else [], budgets_mm2),
                passes_field_spectrum_gain_and_area=swap_pass and all(
                    c["passes_field_spectrum_gain_and_area"] for c in checks),
                passes_field_spectrum_and_gain=swap_pass and all(
                    c["passes_field_spectrum_and_gain"] for c in checks),
                tooth_cap=tooth_cap, pump_pitch_ghz=pitch_ghz, pump_span_limit_thz=span_thz,
                widths=checks, swap=swap, physical=physical)
