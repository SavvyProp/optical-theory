"""Price copies of a native input comb feeding a fixed number of parallel row buses.

The optical reference is one lossless copy of the incident field divided by
sqrt(1056) at every section. Pump masks may compensate repeatable loss by slot.
The eight native preamplifiers and all destination optics are priced separately.
"""

from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

HERE = Path(__file__).resolve().parent
C = 0.299792458  # mm / ps
NG = 2.2
T = 1000 / 24
MACS = 1024**2
RAILS = 8
TEETH = 132
MATERIAL = json.loads((HERE.parent / "eight-rail-energy-3h/materials/cards.json").read_text())[
    "reference_low_loss_fig2_gvd"
]
CARDS = {
    "low": dict(
        coupler_db=0.04,
        access_db=0.05,
        passive_db_cm=0.036,
        switch_db=0.15,
        passive_pitch_mm=0.01,
        coupler_mm2=0.0012,
        electrode_width_mm=0.11,
        trim_mm2=0.003,
    ),
    "component": dict(
        coupler_db=0.11,
        access_db=0.15,
        passive_db_cm=0.036,
        switch_db=0.15,
        passive_pitch_mm=0.02,
        coupler_mm2=0.60 / 7,
        electrode_width_mm=0.25,
        trim_mm2=0.06,
    ),
}
FAMILIES = ("tree", "fixed", "variable", "fiber_tree", "fiber_arms")


def db_to_power(db):
    return 10.0 ** (-np.asarray(db) / 10.0)


def loss_db(power):
    return -10.0 * np.log10(np.maximum(power, 1e-300))


@lru_cache(maxsize=256)
def electrode_transfer(mm, group, issue_ps, n):
    """Archived terminated line, conductor/dielectric loss and finite 110 GHz source."""
    f = np.fft.rfftfreq(n, issue_ps / n)
    ghz = 1000 * f
    atten = (0.26 * (1 + 1j) * np.sqrt(ghz) + 0.008 * ghz) * np.log(10) / 200
    z = (np.arange(16) + 0.5) * mm / 16
    element = np.exp(
        -atten[:, None] * z - 2j * np.pi * f[:, None] * (2.23 - NG) * (z - mm / 2) / C
    ).mean(axis=1)
    transfer = (mm / 23.0) * element / (1 + 1j * ghz / 110.0)
    return transfer * np.exp(-atten[None, :] * np.arange(group)[:, None] * (mm + 0.5))


def drive_wave(
    normalized,
    times_ps,
    issue_ps,
    electrode_mm,
    rf_group,
    edge_ps,
    margin_ps,
    static_bias,
    sample_positions=None,
    sample_offsets=None,
):
    """One complete periodic waveform. Voltages are delivered through a matched 50-ohm load."""
    n = 4096
    dt = issue_ps / n
    time = np.arange(n) * dt
    target = np.zeros(n)
    flat = T / 2 + margin_ps / 2
    for center, angle in zip(times_ps, normalized):
        sep = np.abs((time - center + issue_ps / 2) % issue_ps - issue_ps / 2)
        ramp = np.clip((flat + edge_ps - sep) / edge_ps, 0.0, 1.0)
        target += (angle - static_bias) * (0.5 - 0.5 * np.cos(np.pi * ramp))
    H = electrode_transfer(electrode_mm, rf_group, issue_ps, n)
    inverse = H.conj().mean(axis=0) / (
        (np.abs(H) ** 2).mean(axis=0) + (0.024 * electrode_mm / 23.0) ** 2
    )
    drive = np.clip(np.fft.irfft(np.fft.rfft(target) * inverse, n=n), -8.0, 8.0)
    actual = np.fft.irfft(H * np.fft.rfft(drive), n=n, axis=-1) + static_bias
    positions = times_ps if sample_positions is None else sample_positions
    offsets = (np.arange(65) / 64.0 - 0.5) * T if sample_offsets is None else sample_offsets
    sample_times = (positions[:, None] + offsets[None, :]) % issue_ps
    loc = sample_times / dt
    idx = np.floor(loc).astype(int)
    frac = loc - idx
    trace = actual[:, idx % n] * (1 - frac) + actual[:, (idx + 1) % n] * frac
    price = dt * np.sum(drive**2) / (50 * 0.65)
    return trace, float(price), float(np.max(np.abs(drive)))


def _round_trip(B, slot_ps, a, family, el):
    length = B * slot_ps * C / NG
    # Delay structure includes the physical electrode length, so count its
    # propagation only once. Component insertion excess is added separately.
    passive_mm = max(0.0, length - el)
    if length < el + 1.5:
        raise ValueError("Loop too short for electrode and access")
    through = a["switch_db"] + passive_mm * a["passive_db_cm"] / 10
    if family == "fixed":
        through += a["coupler_db"]
    return length, through


def _fixed_tap(laps, eta):
    def cost(q):
        p = q * (eta * (1 - q)) ** np.arange(laps)
        return np.mean(1.0 / p)

    return float(minimize_scalar(cost, bounds=(0.001, 0.99), method="bounded").x)


def _variable_tap(laps, eta, exponent):
    # Output power is proportional to eta^(exponent*j); exponent=0 gives
    # uniform copies and 1/2 minimizes the mean ideal inverse-copy power.
    n = np.arange(laps)
    initial_shares = eta ** ((exponent - 1) * n)
    return initial_shares / np.cumsum(initial_shares[::-1])[::-1]


def ring_program(
    family, B, S, slot_ps, issue_ps, a, electrode_mm, tap, exponent, edge_ps, margin_ps, phase_bias
):
    K = S // B
    length, lap_db = _round_trip(B, slot_ps, a, family, electrode_mm)
    eta = float(db_to_power(lap_db))
    word_centers = np.arange(K) * B * slot_ps
    # If a finite idle gap follows the train, dump a fixed-tap residue at the next lap.
    # For a matching frame boundary the input-replacement event is the dump.
    separate_dump = issue_ps - S * slot_ps > T + margin_ps + 2 * edge_ps
    if family == "fixed":
        q = _fixed_tap(K, eta) if tap is None else tap
        states = np.array([1.0, 1.0]) if separate_dump else np.ones(1)
        times = np.array([0.0, S * slot_ps]) if separate_dump else np.zeros(1)
        bias = 0.0
        qideal = np.full(K, q)
    else:
        qideal = _variable_tap(K, eta, exponent)
        states = 2 * np.arccos(np.sqrt(qideal)) / np.pi
        states[0] = 2 * np.arcsin(np.sqrt(qideal[0])) / np.pi
        times = word_centers
        bias = float(np.mean(states) if phase_bias is None else phase_bias)
    return states, times, bias, qideal, length, eta, lap_db


def _ring(
    family,
    B,
    S,
    slot_ps,
    issue_ps,
    a,
    electrode_mm,
    rf_group,
    tap,
    exponent,
    edge_ps,
    margin_ps,
    phase_bias,
    sample_offsets=None,
):
    K = S // B
    states, times, bias, qideal, length, eta, lap_db = ring_program(
        family, B, S, slot_ps, issue_ps, a, electrode_mm, tap, exponent, edge_ps, margin_ps, phase_bias
    )
    samples = np.arange(K + 1) * B * slot_ps
    actual, pj, vmax = drive_wave(
        states,
        times,
        issue_ps,
        electrode_mm,
        rf_group,
        edge_ps,
        margin_ps,
        bias,
        samples,
        sample_offsets,
    )
    angles = actual * np.pi / 2
    if family == "fixed":
        q = qideal[0]
        # The load switch bypasses the returning field for a fresh injection.
        source = np.sin(angles[:, 0])[:, None, :]
        retention = np.cos(angles[:, 1:K])
        held = np.concatenate([source, source * np.cumprod(retention, axis=1)], axis=1)
        out = np.sqrt(q) * held * (np.sqrt(eta * (1 - q)) ** np.arange(K))[None, :, None]
        remainder = held[:, -1] * np.sqrt(1 - q) * (np.sqrt(eta * (1 - q)) ** (K - 1))
        residue = remainder * np.cos(angles[:, K])
        first_trans = db_to_power(a["switch_db"] + a["coupler_db"])
    else:
        out = np.zeros((rf_group, K, angles.shape[-1]))
        # Source enters the first input arm, returning light the other.
        out[:, 0] = np.sin(angles[:, 0])
        held = np.cos(angles[:, 0])
        for j in range(1, K):
            held = held * np.sqrt(eta)
            out[:, j] = held * np.cos(angles[:, j])
            held = held * np.sin(angles[:, j])
        residue = held
        first_trans = db_to_power(a["switch_db"])
    return dict(
        traces=out * np.sqrt(first_trans),
        ideal_tap=qideal,
        length=length,
        lap_db=lap_db,
        rf_fj_mac=RAILS / rf_group * pj * 1000 / MACS,
        peak_v=vmax,
        bias=bias,
        residue_max=float(np.max(np.abs(residue))),
        pj_line=pj,
        independent_drivers=RAILS // rf_group,
    )


def evaluate(
    m,
    family="tree",
    slot_ps=180.0,
    card="low",
    burst=1,
    tap=None,
    electrode_mm=4.5,
    exponent=0.5,
    rf_group=1,
    issue_ns=6.7,
    edge_ps=16.0,
    margin_ps=10.0,
    phase_bias=None,
    fiber_interface_db=0.5,
    fiber_coupler_db=0.12,
    guide_mm=9.0,
    half_fanout=False,
    fiber_levels=1,
):
    """Return complete input fanout geometry & transfer for each chronological slot.

    A fixed/variable tap loop emits K=S/B separate tap events, each followed
    by a passive B-copy temporal butterfly. B=1 creates all copies in the loop.
    Area includes per-input initial DFG-column flight deskew, RF partner deskew,
    spatial fanout and row input access loss. Matrix access component site area
    is counted upstream by the area ledger (included here only as loss).
    """
    if m not in (32, 64, 128) or family not in FAMILIES or rf_group not in (1, 2, 4, 8):
        raise ValueError("Unsupported m, replay family or RF grouping")
    a = CARDS[card].copy()
    S = 1024 // m
    # A half-spectrum emitter at m=32 needs ceil(66/4)=17 physical leaves.
    # Unused edge rows on the last offset still receive their input share.
    buses = math.ceil((528 if half_fanout else 1056) / S)
    fanout = buses * S
    B = S if family in ("tree", "fiber_tree", "fiber_arms") else burst
    if B < 1 or B & (B - 1) or S % B or (family in ("fixed", "variable") and B == S):
        raise ValueError("burst must be a proper power-of-two factor for a replay loop")
    spacing = float(slot_ps)
    issue_ps = max(issue_ns * 1000.0, S * spacing)
    fj = 0.0
    switches = drivers = trims = ports = 0
    loop_mm = rf_deskew_mm = 0.0
    rf_loss_db = 0.0
    ring_detail = {}
    if family in ("fixed", "variable"):
        rr = _ring(
            family,
            B,
            S,
            spacing,
            issue_ps,
            a,
            electrode_mm,
            rf_group,
            tap,
            exponent,
            edge_ps,
            margin_ps,
            phase_bias,
        )
        traces = rr.pop("traces")
        # Calibrate the pump to each delivered time-window mean field.
        amp = traces.mean(axis=2)
        avg_inverse_p = np.mean(amp**-2, axis=0)
        error = traces / amp[:, :, None] - 1
        ring_detail = dict(
            extraction_fractions=rr.pop("ideal_tap").tolist(),
            **rr,
            residual_field_relative_to_weakest_copy=rr["residue_max"] / np.min(np.abs(amp)),
            waveform_rms=float(np.sqrt(np.mean(error**2))),
            waveform_worst=float(np.max(abs(error))),
        )
        # Add attenuation on matched driver partner offsets once pre/post so
        # a driver group's total flight is equal even for different sites.
        rf_deskew_mm = RAILS * (rf_group - 1) * (electrode_mm + 0.5) * 2.23 / NG
        rf_loss_db = (rf_group - 1) * (electrode_mm + 0.5) * 2.23 / NG * a["passive_db_cm"] / 10
        ring_cost_db = loss_db((S / B) / avg_inverse_p)
        loop_mm = RAILS * max(0.0, rr["length"] - electrode_mm)
        fj = rr["rf_fj_mac"]
        switches = RAILS
        drivers = RAILS // rf_group
        trims = RAILS * (1 + (family == "variable"))
    else:
        ring_cost_db = np.zeros(1)
    branches = 2 if B > 1 else 1
    leaves = np.array([buses // branches + int(i < buses % branches) for i in range(branches)])
    uneven = branches * np.sum((leaves / buses) ** 2)
    spatial_depth = math.ceil(math.log2(max(leaves)))
    tree_depth = int(math.log2(B)) + int(B > 1)
    dt_mm = spacing * C / NG
    stage_count = int(math.log2(B))
    stage_steps = 2 ** np.arange(stage_count)
    raw_arm_mm = RAILS * stage_steps * dt_mm
    chip_arm_mm = raw_arm_mm.copy()
    arm_loss_db = stage_steps * dt_mm * a["passive_db_cm"] / 10
    if family == "fiber_tree":
        # 1 chip-to-fiber feed and two complementary fiber-to-chip returns per rail.
        temporal_loss = tree_depth * fiber_coupler_db + 2 * fiber_interface_db
        spatial_loss = spatial_depth * a["coupler_db"]
        chip_arm_mm[:] = 0
        fiber_mm = RAILS * (B - 1) * spacing * C / 1.468
        arm_loss_db = stage_steps * spacing * C / 1.468 * 0.0002 / 1000  # 0.2 dB/km
        ports = RAILS * (1 + branches)
    else:
        temporal_loss = tree_depth * a["coupler_db"]
        spatial_loss = spatial_depth * a["coupler_db"]
        fiber_mm = 0.0
        if family == "fiber_arms":
            if fiber_levels not in range(1, stage_count + 1):
                raise ValueError("Choose a valid number of external delay arms.")
            # Keep the balanced coupler itself and the spatial branches on chip;
            # each off-chip delay is a physical feed and separate return landing.
            fiber_steps = stage_steps[-fiber_levels:]
            chip_arm_mm[-fiber_levels:] = 0
            fiber_mm = float(RAILS * sum(fiber_steps) * spacing * C / 1.468)
            arm_loss_db[-fiber_levels:] = (
                2 * fiber_interface_db + fiber_steps * spacing * C / 1.468 * 0.0002 / 1000
            )
            ports = 2 * RAILS * fiber_levels
    temporal_mm = float(chip_arm_mm.sum())
    path_bits = (np.arange(B)[:, None] & stage_steps) > 0
    burst_delay_db = path_bits @ arm_loss_db
    base = (
        temporal_loss
        + spatial_loss
        + a["access_db"]
        + float(loss_db(1 / uneven))
        + rf_loss_db
        + 10 * np.log10(fanout / 1056)
    )
    slot_db = base + np.repeat(ring_cost_db, B) + np.tile(burst_delay_db, S // B)
    initial_mm = sum(range(RAILS)) * (guide_mm * MATERIAL["ng_idler"] / NG + 1.8)
    column_db = np.arange(RAILS) * (guide_mm * MATERIAL["ng_idler"] / NG + 1.8) * a["passive_db_cm"] / 10
    temporal_couplers = RAILS * tree_depth if family != "fiber_tree" else 0
    spatial_couplers = RAILS * (buses - branches)
    taps = RAILS if family == "fixed" else 0
    area_sites = dict(
        input_spatial_fanout=spatial_couplers * a["coupler_mm2"],
        time_couplers=(temporal_couplers + taps) * a["coupler_mm2"],
        switches=switches * electrode_mm * a["electrode_width_mm"],
        trims=trims * a["trim_mm2"],
        input_slot_delays=temporal_mm * a["passive_pitch_mm"],
        input_loop_delays=loop_mm * a["passive_pitch_mm"],
        rf_partner_deskew=rf_deskew_mm * a["passive_pitch_mm"],
        initial_DFG_column_alignment=initial_mm * a["passive_pitch_mm"],
        fiber_interfaces=ports * 0.0381,
    )
    spatial_bank_offset = (loss_db(buses / (branches * leaves)) - loss_db(1 / uneven)).tolist()
    return dict(
        m=m,
        family=family,
        burst=B,
        buses=buses,
        slots=S,
        slot_ps=spacing,
        allocation=card,
        half_fanout=half_fanout,
        issue_ns=issue_ps / 1000,
        slot_input_excess_db=slot_db.tolist(),
        guide_mm=guide_mm,
        split_groups=leaves.tolist(),
        group_relative_input_db=spatial_bank_offset,
        mean_inverse_input_power=float(np.mean(10 ** (slot_db / 10))),
        rf_fj_mac=fj,
        area_mm2=sum(area_sites.values()),
        area_sites_mm2=area_sites,
        additional_data_fiber_ports=ports,
        electrode_mm=electrode_mm,
        rf_group=rf_group,
        rf_drivers=drivers,
        input_loop_count=switches,
        edge_ps=edge_ps,
        margin_ps=margin_ps,
        phase_bias=phase_bias,
        native_spatial_couplers=spatial_couplers,
        temporal_couplers_onchip=temporal_couplers + taps,
        external_delay_length_mm=fiber_mm,
        fanout_delay_length_mm=temporal_mm,
        loop_passive_length_mm=loop_mm,
        fiber_arm_levels=fiber_levels if family == "fiber_arms" else 0,
        electrode_sites=switches,
        initial_column_deskew_length_mm=initial_mm,
        additional_amplifier_count=0,
        column_input_excess_db=column_db.tolist(),
        amplifier_noise_photons_added=0.0,
        tap_exponent=exponent,
        ring=ring_detail,
    )


def wave_transfer(m, family="tree", fs=512, **settings):
    """Field relative to slot_input_excess_db, order (slot, rail, 3*fs samples).

    All phases stable under passive routing are absorbed in the mask. The
    signed MZI sinusoidal transfer is retained through every occupied or guard
    timestamp of the three-word input. Attenuation averaged into the caller's
    compiled mask is applied separately through slot_input_excess_db.
    """
    record = evaluate(m, family, **settings)
    S = record["slots"]
    if family not in ("variable", "fixed"):
        return np.ones((S, RAILS, 3 * fs))
    B = record["burst"]
    args = (
        family,
        B,
        S,
        record["slot_ps"],
        1000 * record["issue_ns"],
        CARDS[record["allocation"]],
        record["electrode_mm"],
        record["rf_group"],
        settings.get("tap"),
        settings.get("exponent", 0.5),
        settings.get("edge_ps", 16.0),
        settings.get("margin_ps", 10.0),
        settings.get("phase_bias"),
    )
    short = _ring(*args)["traces"]
    mean = short.mean(axis=-1)
    scale = np.sqrt((mean**-2).mean(axis=0))
    times = (np.arange(3 * fs) / fs - 1.5) * T
    trace = _ring(*args, sample_offsets=times)["traces"] * scale[None, :, None]
    by_slot = np.repeat(trace, B, axis=1)[:, :S].transpose(1, 0, 2)
    return by_slot[:, np.arange(RAILS) % record["rf_group"], :]
