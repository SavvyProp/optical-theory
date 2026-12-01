"""Reprice measured optical launches and terminated RF waveforms for one MVM stage.

All measured energies are pJ for an entire array per issued vector. Only the
last conversion divides by the number of useful real MACs. A source term is
incident on the return coupler and already includes its injection penalty.
"""
from dataclasses import asdict, dataclass, replace
from math import isfinite
from statistics import fmean


@dataclass(frozen=True)
class Pricing:
    pump_source_efficiency: float = 1.
    weight_source_efficiency: float | None = None
    amplifier_source_efficiency: float | None = None
    pump_delivery_db: float = 0.
    weight_preparation_efficiency: float = 1.
    amplifier_pulse_efficiency: float = 1.
    rf_efficiency: float = .65
    rf_idle_mw_per_channel: float = 0.
    rf_all_in_mw_per_channel: float | None = None
    control_mw: float = 0.
    utilization: float = 1.
    charge_native_source: bool = False
    native_source_efficiency: float = .25
    native_delivery_db: float = 1.
    cold_weight_program_pj: float = 0.
    dynamic_control_pj: float = 0.

    def on_chip_pumps(self):
        """Count newly injected optical joules at the pump couplers and preserve the electrical loads."""
        return replace(self, pump_source_efficiency=1., weight_source_efficiency=None,
                       amplifier_source_efficiency=None, pump_delivery_db=0.,
                       weight_preparation_efficiency=1., amplifier_pulse_efficiency=1.)

    @classmethod
    def from_recorded(cls, values):
        """Complete old partial ledgers at their historical electrical reference plane."""
        return cls(**({"pump_source_efficiency": .10, "pump_delivery_db": 1.5} | values))

    @classmethod
    def for_config(cls, config):
        """Use one pump reference plane throughout a new replay or campaign."""
        boundary = config.get("pump_boundary", "on_chip")
        values = config.get("pricing", {})
        if boundary == "on_chip":
            return cls(**values).on_chip_pumps()
        if boundary == "electrical":
            return cls.from_recorded(values)
        raise ValueError(f"Unknown pump reference plane {boundary!r}.")

    @property
    def pump_boundary(self):
        weight = self.weight_source_efficiency or self.pump_source_efficiency
        amplifier = self.amplifier_source_efficiency or self.pump_source_efficiency
        if (weight, amplifier, self.pump_delivery_db, self.weight_preparation_efficiency,
                self.amplifier_pulse_efficiency) == (1., 1., 0., 1., 1.):
            return "on_chip"
        return "electrical"

    def __post_init__(self):
        for name in ("pump_source_efficiency", "weight_preparation_efficiency",
                     "amplifier_pulse_efficiency", "rf_efficiency", "utilization",
                     "native_source_efficiency"):
            value = getattr(self, name)
            if not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1].")
        for name in ("weight_source_efficiency", "amplifier_source_efficiency"):
            override = getattr(self, name)
            if override is not None and not 0 < override <= 1:
                raise ValueError(f"{name} must be in (0, 1].")
        for name in ("pump_delivery_db", "rf_idle_mw_per_channel", "control_mw",
                     "native_delivery_db", "cold_weight_program_pj", "dynamic_control_pj"):
            _nonnegative(getattr(self, name), name)
        if self.rf_all_in_mw_per_channel is not None:
            _nonnegative(self.rf_all_in_mw_per_channel, "RF all-in power")
            if self.rf_idle_mw_per_channel:
                raise ValueError("A measured all-in RF power already covers the driver's idle draw.")


def _nonnegative(value, name):
    value = float(value)
    if not isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative.")
    return value


def opa_meter(cell):
    """Get all-rail optical injection energy before the fixed reservoir coupler."""
    if cell is None:
        return None
    factor = cell.m * cell.winenergy / (cell.slope_opa * (1. - cell.o.coupling**2))
    return {"cold_source_optical_pj": float(factor * cell.r**2),
            "hot_source_optical_pj": float(factor * cell.feed**2)}


def _cold_fraction(reads):
    if reads is None:
        return 0.
    if isinstance(reads, bool) or int(reads) != reads or reads < 1:
        raise ValueError("Residence must be a positive whole number of reads or None for continuous reuse.")
    return 1. / reads


def _average_launch(cold, hot, fraction):
    return fraction * cold + (1. - fraction) * hot


def price_stage(raw_meter, weights_reads=96, amplifier_reads=2048, pricing=None):
    """Return independent component, workload and duty-cycle prices in fJ/real MAC.

    The primary boundary accepts a prepared optical vector. When requested, the
    ideal optical-carrier electricity for a standalone input is charged only
    to stage 1 of a cascade. Scenario prices reuse the measured field behavior.
    Changing optical path loss, feedback amplitude or gain requires a replay.
    """
    pricing = Pricing() if pricing is None else pricing
    wc = _cold_fraction(weights_reads)
    ac = _cold_fraction(amplifier_reads)
    weights = [_nonnegative(v, "weight source optical pJ") for v in raw_meter["weight_source_optical_pj"]]
    if len(weights) < 2:
        raise ValueError("A resident trace requires one cold weight fill and at least one hot fill.")
    cold, hot = weights[0], fmean(weights[1:])
    direct = _nonnegative(raw_meter["weight_direct_optical_pj"], "direct weight optical pJ")
    gates = _nonnegative(raw_meter["rf_line_pj"], "RF line pJ")
    macs = raw_meter["macs"]
    if isinstance(macs, bool) or int(macs) != macs or macs <= 0:
        raise ValueError("One stage must have a positive integer useful MAC count.")
    pj_to_fj_per_mac = 1000. / macs
    issue = _nonnegative(raw_meter["issue_ns"], "issued vector interval")
    if issue == 0:
        raise ValueError("Issued vector interval must be positive.")
    stage = raw_meter["stage"]
    if stage not in (1, 2):
        raise ValueError("Expected stage number 1 or 2.")

    def reservoir(name):
        meter = raw_meter[name]
        if meter is None:
            return (0., 0.)
        return tuple(_nonnegative(meter[k], f"{name} {k}") for k in
                     ("cold_source_optical_pj", "hot_source_optical_pj"))

    row = reservoir("row")
    front = reservoir("input")
    # Optical transmission is a power ratio. Loss is charged only on newly
    # injected energy. Its effect on returned light is in the waveform replay.
    transmission = 10.**(-pricing.pump_delivery_db / 10)
    weight_source = pricing.weight_source_efficiency or pricing.pump_source_efficiency
    amplifier_source = pricing.amplifier_source_efficiency or pricing.pump_source_efficiency
    weight_wall = weight_source * transmission * pricing.weight_preparation_efficiency
    amplifier_wall = amplifier_source * transmission * pricing.amplifier_pulse_efficiency
    if "rf_driver_channels" not in raw_meter and (
            pricing.rf_idle_mw_per_channel or pricing.rf_all_in_mw_per_channel is not None):
        raise ValueError("Positive driver bias requires a physical driver-channel count.")
    channels = _nonnegative(raw_meter.get("rf_driver_channels", 0), "RF driver count")
    constant_mw = pricing.control_mw + pricing.rf_idle_mw_per_channel * channels
    constant_mw += _nonnegative(raw_meter.get("rf_bias_mw", 0.), "fixed hardware bias mW")
    # mW x ns = pJ. Static devices remain enabled between issues; event-driven
    # switch pulses and pump injections are charged once per completed vector.
    static = constant_mw * issue / pricing.utilization
    rf_wall = gates / pricing.rf_efficiency
    if pricing.rf_all_in_mw_per_channel is not None:
        rf_wall = channels * pricing.rf_all_in_mw_per_channel * issue / pricing.utilization
        if rf_wall < gates:
            raise ValueError("All-in RF supply power is below the required 50-ohm delivered waveform energy.")

    native = raw_meter.get("native_signal_optical_pj")
    if isinstance(native, (list, tuple)):
        native = fmean(_nonnegative(v, "native signal pJ") for v in native)
    elif native is not None:
        native = _nonnegative(native, "native signal pJ")
    if pricing.charge_native_source and stage == 1 and native is None:
        raise ValueError("Charging initial optical-carrier energy requires a native signal meter.")
    native_optional = (None if native is None else
                       native / (pricing.native_source_efficiency * 10**(-pricing.native_delivery_db/10)))
    native_charge = native_optional if pricing.charge_native_source and stage == 1 else 0.

    def parts(w_fraction, a_fraction, cold_weight):
        values = {
            "matrix_weight_pump": _average_launch(cold_weight, hot, w_fraction) / weight_wall,
            "row_pump": _average_launch(*row, a_fraction) / amplifier_wall,
            "input_pump": _average_launch(*front, a_fraction) / amplifier_wall,
            "rf_switches": rf_wall,
            "native_input": native_charge,
            "fixed_bias_and_control": static,
            "weight_programming": pricing.cold_weight_program_pj * w_fraction,
            "dynamic_control": pricing.dynamic_control_pj,
        }
        return {key: value * pj_to_fj_per_mac for key, value in values.items()}

    primary = parts(wc, ac, cold)
    matrix_optical = _average_launch(cold, hot, wc)
    row_optical = _average_launch(*row, ac)
    front_optical = _average_launch(*front, ac)
    return {
        "pump_boundary": pricing.pump_boundary,
        "total_fj_mac": sum(primary.values()), "parts_fj_mac": primary,
        "first_fj_mac": sum(parts(1., 1., cold).values()),
        "fresh_matrix_fj_mac": sum(parts(1., ac, cold).values()),
        "fresh_direct_fj_mac": sum(parts(1., ac, direct).values()),
        "synchronous_block_reset_fj_mac": sum(parts(wc, wc, cold).values()),
        "hot_fj_mac": sum(parts(0., 0., cold).values()),
        "prepared_core_fj_mac": (matrix_optical/weight_source +
                                 (row_optical + front_optical)/amplifier_source +
                                 gates/pricing.rf_efficiency) * pj_to_fj_per_mac,
        "legacy_launch_boundary_fj_mac": ((matrix_optical + row_optical + front_optical)/.25 +
                                          gates/.65) * pj_to_fj_per_mac,
        "optional_native_external_carrier_fj_mac": (None if native_optional is None
                                                    else native_optional * pj_to_fj_per_mac),
        "delivered_optical_pj": {"matrix_weight": matrix_optical, "row": row_optical, "input": front_optical},
        "weights_reads": weights_reads, "amplifier_reads": amplifier_reads, "hot_weight_samples": len(weights)-1,
        "delivery": {"fresh_transmission": transmission, "weight_electric_to_optical": weight_wall,
                     "amplifier_electric_to_optical": amplifier_wall},
        "pricing": asdict(pricing),
    }
