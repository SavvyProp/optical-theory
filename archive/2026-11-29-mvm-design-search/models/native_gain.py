"""Check a loaded optical restoration budget at native MVM data ports.

preamp_gain_db is the worst supported useful-signal power gain relative to
the commanded Wx, expressed at the native carrier and field scale. Include
all losses through the input of the final restorer, including any split,
conversion, recombination and translation. available_gain_db is the usable
restoration gain over that same comb and load, including remaining losses.
Positive excess gain is adjustable down to unity, with trim if necessary.

The two peak powers refer to the same output plane and pulse conditions.
restoration_wall_mw is the average wall draw for restoration at the stated
vector rate and load. Its fJ/MAC contribution belongs in a system ledger
once, including when an existing amplifier or writer line already covers it.

Optional independent_added_field_rms is the complete calibrated stage's
independent excess field noise in units of one native coordinate. For a
unity-gain identity chain, D stages add D times the one-stage variance.
The corresponding 10% depth diagnostic excludes incident noise from each
stage's added variance. Arbitrary matrix programs propagate noise differently.
"""
from fractions import Fraction
from math import isfinite, log10
from sys import float_info


_NUMERIC_FIELDS = (
    "preamp_gain_db", "available_gain_db", "required_peak_output_mw",
    "linear_output_limit_mw", "restoration_wall_mw", "rate_gvec_s",
)


def _finite_number(value):
    if type(value) is int:
        return abs(value) <= float_info.max
    return type(value) is float and isfinite(value)


def validate_gain_budgets(records):
    """Validate JSON records, permitting at most one operating point per design and width."""
    if not isinstance(records, list):
        raise ValueError("Gain budgets must be a list of operating-point records.")
    seen = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Each gain budget must be an object.")
        for field in ("experiment", "source"):
            if not isinstance(record.get(field), str) or not record[field].strip():
                raise ValueError(f"Gain budget requires a nonempty {field}.")
        width = record.get("width")
        if type(width) is not int or width < 2:
            raise ValueError("Gain budget width must be an integer of at least two.")
        for field in _NUMERIC_FIELDS:
            value = record.get(field)
            if not _finite_number(value):
                raise ValueError(f"Gain budget {field} must be a finite number.")
        for field in ("required_peak_output_mw", "linear_output_limit_mw", "rate_gvec_s"):
            if record[field] <= 0:
                raise ValueError(f"Gain budget {field} must be positive.")
        for field in ("available_gain_db", "restoration_wall_mw"):
            if record[field] < 0:
                raise ValueError(f"Gain budget {field} must be nonnegative.")
        if record["preamp_gain_db"] < 0 and record["available_gain_db"] > 0 and record["restoration_wall_mw"] == 0:
            raise ValueError("Active restoration requires positive restoration_wall_mw.")
        if "independent_added_field_rms" in record:
            sigma = record["independent_added_field_rms"]
            if not _finite_number(sigma) or sigma <= 0:
                raise ValueError("independent_added_field_rms must be positive and finite.")
        key = (record["experiment"], width)
        if key in seen:
            raise ValueError(f"Duplicate gain budget for {key[0]} at width {width}.")
        seen.add(key)
    return records


def assess_native_gain(records, experiment, width):
    """Evaluate conditional power restoration. Noise and cascade accuracy are separate checks."""
    budgets = validate_gain_budgets([] if records is None else records)
    record = next((r for r in budgets if r["experiment"] == experiment and r["width"] == width), None)
    result = dict(experiment=experiment, width=width, target_net_gain_db=0.,
                  status="unverified", meets_gain_budget=False, source=None,
                  required_restoration_db=None, gain_margin_db=None, gain_shortfall_db=None, linear_output_margin_db=None,
                  restoration_fj_per_mac=None, operating_net_gain_db=None,
                  identity_depth_at_10pct_rms=None)
    if record is None:
        return result
    preamp = record["preamp_gain_db"]
    gain_margin = preamp + record["available_gain_db"]
    peak = record["required_peak_output_mw"]
    limit = record["linear_output_limit_mw"]
    if gain_margin < 0:
        status = "insufficient_gain"
    elif peak > limit:
        status = "saturated"
    else:
        status = "meets_gain_budget"
    wall = Fraction(str(record["restoration_wall_mw"]))
    rate = Fraction(str(record["rate_gvec_s"]))
    try:
        energy = float(1000 * wall / (rate * width**2))
    except OverflowError as exc:
        raise ValueError("Gain budget produces an unrepresentable restoration energy.") from exc
    if not isfinite(energy) or not _finite_number(gain_margin):
        raise ValueError("Gain budget produces an unrepresentable margin or energy.")
    result.update({key: record[key] for key in (*_NUMERIC_FIELDS, "source")})
    if "independent_added_field_rms" in record:
        sigma = record["independent_added_field_rms"]
        result["independent_added_field_rms"] = sigma
        if status == "meets_gain_budget":
            # Use the declared decimal RMS so boundary values and tiny positive
            # noises yield exact integer depths without a floating-point overflow.
            ratio = Fraction(1, 10) / Fraction(str(sigma))
            result["identity_depth_at_10pct_rms"] = int(ratio**2)
    result.update(status=status, meets_gain_budget=status == "meets_gain_budget",
                  required_restoration_db=max(0., -preamp), gain_margin_db=gain_margin,
                  gain_shortfall_db=max(0.,-gain_margin),
                  linear_output_margin_db=10. * (log10(limit) - log10(peak)),
                  restoration_fj_per_mac=energy,
                  operating_net_gain_db=0. if status == "meets_gain_budget" else None)
    return result
