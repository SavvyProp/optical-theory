"""Terminated RF pulses for the 1024-square array's separate native return switches.

The common-return drive provides the actual RF pulse energy for each geometrical
group size and aperture. A new bank of partial-result electrodes uses the
already characterized one-word pulse. The signal-bank partners and the
partial-bank partners have the same order and optical time offsets.
"""
from collections import Counter
from functools import lru_cache
import json
from math import ceil, fsum, isclose, log10
from pathlib import Path
import sys

GEOMETRY_SCHEMA = "separate-native-two-windows-v1"
SCHEMA = "separate-native-replay-aperture-v2"
N_GUIDES = 128
N_RAILS = 8
WORD_PS = 1000 / 24
SIGNAL_WINDOW_PS = WORD_PS * (1 + 65 / 132)
REFERENCE_EFFICIENCY = .65


def _groups(count, group):
    full, rem = divmod(count, group)
    return Counter([group] * full + ([rem] if rem else []))


def grouped_deskew(guides, rf_mm, rf_group):
    """Pre/post optical deskew for the guard, local native-bank pair and shutter."""
    source = Path(__file__).resolve().parent.parent / "2026-11-29-mvm-design-search/results/spatial-awgr-4h/parametric"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from rf_drive import delay_area
    step = (rf_mm + .5) * 2.23 / 2.2
    area = length = longest = 0.
    for count in (N_RAILS, guides, N_RAILS):
        groups = _groups(count, rf_group)
        longest += (max(groups) - 1) * step
        for size, copies in groups.items():
            area += copies * 2 * sum(delay_area(j * step, 1) for j in range(size))
            length += copies * size * (size - 1) * step
    return dict(deskew_area_mm2=area, deskew_optical_length_total_mm=length,
                longest_data_extra_mm=longest, extra_port_loss_db=longest * .15 / 10,
                added_latency_ps=longest * 2.2 / .299792458)


@lru_cache(maxsize=512)
def _device_pulse(rf_mm, rf_group, size, width):
    """Calculate the same finite, attenuating, terminated traveling-wave electrode."""
    source = Path(__file__).resolve().parent.parent / "2026-11-29-mvm-design-search/results/spatial-awgr-4h/parametric"
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    from rf_drive import Electrode, pulse
    electrode = Electrode(rf_mm, group=rf_group, vpi_length=23., desired_ramp=4.5)
    measured = pulse(electrode, size, width)
    if measured is None:
        raise ValueError("No complete switching excursion on a partial-result electrode.")
    return measured


@lru_cache(maxsize=1)
def _saved_pulses():
    return json.loads(Path(__file__).with_name("rf_release_pulses.json").read_text())


def _release_pulse(rf_mm, rf_group, size, width):
    key = f"{float(rf_mm):.9g}/{rf_group}/{size}"
    saved = _saved_pulses().get(key)
    if saved and isclose(saved["width_ps"], width, abs_tol=1e-9, rel_tol=0):
        return saved["pulse"]
    return _device_pulse(rf_mm, rf_group, size, width)


def separate_return_drive(common, rf_mm, rf_group):
    """Price the archived separate-port schedule, using a saved common RF measurement.

    Returns one-stage line energy before the driver-efficiency division, and
    the comparison at the reference 65% driver efficiency. A fallback uses
    the actual RF transfer model for grouping remainders missing in the record.
    """
    if common.get("pulse_schedule") == SCHEMA:
        return dict(common)
    if int(rf_group) != rf_group or rf_group < 1 or rf_mm <= 0:
        raise ValueError("RF geometry needs a positive integer group and positive electrode length.")
    local = _groups(N_GUIDES, rf_group)
    rail = _groups(N_RAILS, rf_group)
    waveforms = common["waveforms"]
    banks = []
    pos = 0
    for sizes in (local, rail, rail):
        pulse_by_size = {p["source_terms"]: p for p in waveforms[pos:pos + len(sizes)]}
        if pulse_by_size.keys() != sizes.keys():
            raise ValueError("RF pulse groups do not match the stated geometry.")
        banks.append(pulse_by_size)
        pos += len(sizes)
    if pos != len(waveforms):
        raise ValueError("RF drive includes an unknown pulse bank.")
    if not all(isclose(p["dc_vpi"], 23 / rf_mm, rel_tol=1e-9) for p in waveforms):
        raise ValueError("Saved RF waveforms use a different electrode length or voltage-length product.")
    long_pulses, short_pulses, shutter_pulses = banks
    missing = local.keys() - short_pulses.keys()
    for size in missing:
        short_pulses[size] = _device_pulse(rf_mm, rf_group, size, WORD_PS)
    # banked_star.NativeBanks.flow opens at -edge/2 and closes at
    # (1+span+final_signal_walk)*T + edge/2. That is the partial-result
    # emission aperture regardless of the shorter nominal idler word.
    release_width = WORD_PS * (1 + 66 / 132) + common["edge_ps"]
    release_pulses = {size: _release_pulse(rf_mm, rf_group, size, release_width) for size in local}

    def energy(pulses, counts):
        return fsum(pulses[k]["wall_pj"] * n for k, n in counts.items())

    signal = energy(long_pulses, local)
    partial = energy(short_pulses, local)
    guard = energy(short_pulses, rail)
    shutter = energy(shutter_pulses, rail)
    release = energy(release_pulses, local)
    old = 2 * signal + guard + shutter
    if not isclose(old, common.get("common_return_wall_pj", common["driver_wall_pj_vector"]), rel_tol=1e-10):
        raise ValueError("Saved RF pulse energies fail the common-return reconciliation.")
    total = old + partial + release
    release_edge = max(p["equivalent_full_ramp_ps"] for p in release_pulses.values())
    release_leak = max(p["worst_cross_leak_power"]+p["worst_bar_leak_power"] for p in release_pulses.values())
    release_isolation = -10*log10(max(1e-12,release_leak))
    # Each guide services the other stream midway through its 200 ps lap.
    # This bound tests a neighboring occupied partial slot and the other
    # three measured RF pulse banks retain the original minimum dark gap.
    release_guard_ps = min(100.-release_width, common["guard_ps"])
    channels = 2 * ceil(N_GUIDES / rf_group) + 2 * ceil(N_RAILS / rf_group)
    return dict(common, pulse_schedule=SCHEMA, rf_line_pj=total * REFERENCE_EFFICIENCY,
                rf_driver_channels=channels, rf_terminations=channels, driver_wall_pj_vector=total,
                common_return_wall_pj=old, common_return_line_pj=old * REFERENCE_EFFICIENCY,
                extra_line_pj=(partial+release) * REFERENCE_EFFICIENCY,
                geometry_two_short_line_pj=(old + 2*partial) * REFERENCE_EFFICIENCY,
                hypothetical_single_window_line_pj=REFERENCE_EFFICIENCY * (signal + release + guard + shutter),
                physical_fast_electrodes=2*N_GUIDES+2*N_RAILS,
                switched_electrode_windows_per_vector=4*N_GUIDES+2*N_RAILS,
                signal_window_ps=SIGNAL_WINDOW_PS, partial_clear_window_ps=WORD_PS,
                partial_release_window_ps=release_width, partial_release_waveforms=list(release_pulses.values()),
                partial_release_edge_ps=release_edge, partial_release_isolation_db=release_isolation,
                release_rf_guard_ps=release_guard_ps,
                release_rf_eligible=release_isolation>=20 and release_guard_ps>=release_edge+3,
                paired_rf_reference_efficiency=REFERENCE_EFFICIENCY,
                line_pj_by_bank=dict(signal=2*signal*REFERENCE_EFFICIENCY, partial=(partial+release)*REFERENCE_EFFICIENCY,
                                     ingress=guard*REFERENCE_EFFICIENCY, shutter=shutter*REFERENCE_EFFICIENCY),
                deskew_routing="External ingress and egress delays shared across ordered load/release pairs. No RF deskew inside either recirculating loop.")


def reprice_raw_meter(raw, common, rf_mm, rf_group):
    """Upgrade a historic raw meter or copy an already reconciled one without modifying it."""
    drive = separate_return_drive(common, rf_mm, rf_group)
    tag = raw.get("rf_pulse_schedule")
    energy_field = {None: "common_return_line_pj", GEOMETRY_SCHEMA: "geometry_two_short_line_pj",
                    SCHEMA: "rf_line_pj"}
    if tag not in energy_field:
        raise ValueError("Unknown raw RF pulse-schedule identifier.")
    expected = drive[energy_field[tag]]
    if not isclose(raw["rf_line_pj"], expected, rel_tol=1e-9):
        raise ValueError("Raw RF injection disagrees with the identified pulse schedule.")
    return dict(raw, rf_pulse_schedule=SCHEMA, rf_line_pj_legacy_common=drive["common_return_line_pj"],
                rf_line_pj=drive["rf_line_pj"], rf_driver_channels=drive["rf_driver_channels"])
