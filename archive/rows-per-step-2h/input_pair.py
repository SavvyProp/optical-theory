"""Two independent native rails time-interleaved through one passive replica tree.

Existing successive DFG arrival times differ by about 80 ps. Four input
MZIs combine adjacent rail pairs. Both complementary tree ports retain the
full temporal train; eight timed MZIs separate the two rails before the static
spatial splitter. All 128 coordinates on each rail and all chronological
output slots remain distinct. Optional unswitched output splitters pay 3 dB.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from input_replay import C, NG, MACS, T, CARDS, MATERIAL, db_to_power, drive_wave, evaluate

HERE = Path(__file__).resolve().parent
GAIN = 4.561802136771838 / evaluate(128)["mean_inverse_input_power"]


def traces(ip, spec, offsets):
    s = ip["slots"]
    dt = ip["slot_ps"]
    period = ip["issue_ns"] * 1000
    delta = spec["delta_ps"]
    start = np.arange(s) * dt
    cond = spec.get("demux", "active")
    gout = spec.get("output_group", 2)
    gin = spec.get("input_group", 1)
    edge = spec.get("edge_ps", 12.0)
    margin = spec.get("margin_ps", 6.0)
    # Include opposite signed switch states to permit a fixed, zero-power
    # calibrated arm offset and a symmetric RF waveform.
    bias = spec.get("bias", 0.5)
    f0, p0, v0 = drive_wave(
        np.array([1.0, 0.0]),
        np.array([0.0, delta]),
        period,
        spec.get("input_el", 4.5),
        gin,
        edge,
        margin,
        bias,
        np.array([0.0, delta]),
        offsets,
    )
    if cond == "active":
        out_centers = (start[:, None] + np.array([0.0, delta])[None, :]).ravel()
        f1, p1, v1 = drive_wave(
            np.tile([1.0, 0.0], s),
            out_centers,
            period,
            spec.get("output_el", 9.0),
            gout,
            edge,
            margin,
            bias,
            out_centers,
            offsets,
        )
        phase = f1.reshape(gout, s, 2, -1) * np.pi / 2
        output = np.stack([np.sin(phase[:, :, 0]), np.cos(phase[:, :, 1])], axis=2)
        wrong = np.stack([np.cos(phase[:, :, 0]), -np.sin(phase[:, :, 1])], axis=2)
    else:
        output = np.full((1, s, 2, len(offsets)), np.sqrt(0.5))
        wrong = output.copy()
        p1 = v1 = 0.0
    inphase = f0 * np.pi / 2
    src = np.stack([np.sin(inphase[:, 0]), np.cos(inphase[:, 1])], axis=1)
    return src, output, wrong, (4 / gin * p0 + 8 / gout * p1) * 1000 / MACS, max(v0, v1)


def pair_plan(
    m,
    *,
    slot_ps=180.0,
    card="low",
    guide_mm=9.0,
    half_fanout=False,
    issue_ns=6.7,
    input_el=4.5,
    output_el=9.0,
    input_group=1,
    output_group=2,
    edge_ps=12.0,
    margin_ps=6.0,
    bias=0.5,
    demux="active",
    delta_ps=None,
):
    base = evaluate(
        m,
        "tree",
        slot_ps=slot_ps,
        card=card,
        guide_mm=guide_mm,
        half_fanout=half_fanout,
        issue_ns=issue_ns,
    )
    a = CARDS[card]
    step_mm = guide_mm * MATERIAL["ng_idler"] / NG + 1.8
    dfig = step_mm * NG / C
    delta = dfig if delta_ps is None else delta_ps
    if min(delta, slot_ps - delta) < T + margin_ps:
        raise ValueError("Input words would overlap at the optical switch")
    if input_group not in (1, 2, 4) or output_group not in (1, 2) or demux not in ("active", "passive"):
        raise ValueError("Unknown pair switch grouping or output demux")
    if base["issue_ns"] * 1000 - (base["slots"] - 1) * slot_ps - delta < T:
        raise ValueError("Guard interval between independent vectors is too short.")
    spec = dict(
        input_el=input_el,
        output_el=output_el,
        input_group=input_group,
        output_group=output_group,
        edge_ps=edge_ps,
        margin_ps=margin_ps,
        bias=bias,
        demux=demux,
        delta_ps=delta,
    )
    src, out, wrong, rf, vmax = traces(base, spec, (np.arange(65) / 64 - 0.5) * T)
    # Groups may share traveling RF electrodes; bound the average inverse
    # physical input power over true complementary ports and native rail phase.
    combined = src[:, None, None, :, :] * out[None, :, :, :, :]
    amp = combined.mean(axis=-1)
    inverse = (amp**-2).mean(axis=(0, 1, 3))
    distortion = combined / amp[:, :, :, :, None] - 1
    static_db = a["switch_db"] + (a["switch_db"] if demux == "active" else a["coupler_db"])
    pre_pair_mm = (input_group - 1) * (input_el + 0.5) * 2.23 / NG
    post_pair_mm = (output_group - 1) * (output_el + 0.5) * 2.23 / NG if demux == "active" else 0.0
    # At most one offset needs a trim after demux if the chosen internal
    # separation differs from the physical column stagger.
    offset_trim_mm = abs(delta - dfig) * C / NG
    shared_deskew_mm = 4 * delta * C / NG + sum(2 * q * step_mm for q in range(4))
    loss = (
        base["slot_input_excess_db"]
        + 10 * np.log10(inverse)
        + static_db
        + (pre_pair_mm + post_pair_mm + offset_trim_mm / 2) * a["passive_db_cm"] / 10
    )
    area = dict(base["area_sites_mm2"])
    area["input_slot_delays"] /= 2
    area["time_couplers"] /= 2
    area["initial_DFG_column_alignment"] = (shared_deskew_mm + 8 * offset_trim_mm) * a[
        "passive_pitch_mm"
    ]
    area["rf_partner_deskew"] = (4 * pre_pair_mm + 8 * post_pair_mm) * a["passive_pitch_mm"]
    area["switches"] = (4 * input_el + (8 * output_el if demux == "active" else 0)) * a[
        "electrode_width_mm"
    ]
    area["trims"] = (4 + (8 if demux == "active" else 0)) * a["trim_mm2"]
    if demux == "passive":
        area["time_couplers"] += 8 * a["coupler_mm2"]
    return dict(
        spec=dict(m=m, slot_ps=slot_ps, card=card, guide_mm=guide_mm, half_fanout=half_fanout, **spec),
        area_mm2=sum(area.values()),
        area_sites_mm2=area,
        rf_fj_mac=rf,
        slot_input_excess_db=loss.tolist(),
        mean_inverse_input_power=float(np.mean(10 ** (loss / 10))),
        grouped_rms_intraword_amplitude=float(np.sqrt(np.mean(distortion**2))),
        first_word_to_wrong_rail_rms=float(np.sqrt(np.mean(wrong**2))),
        max_rf_voltage=vmax,
        paired_trees=4,
        extra_data_rails=0,
        extra_nonlinear_guides=0,
        independent_rf_drivers=4 // input_group + (8 // output_group if demux == "active" else 0),
        mzi_sites=4 + (8 if demux == "active" else 0),
        native_column_spacing_ps=dfig,
        physical_rail_spacing_ps=delta,
        total_routed_delay_mm=base["fanout_delay_length_mm"] / 2,
    )


def search():
    groups = {}
    for m in (64, 32):
        for card in ("low", "component"):
            rows = []
            for dt in (140.0, 150.0, 160.0, 167.5, 180.0, 200.0):
                for dst in ("active", "passive"):
                    for el in (3.0, 4.5, 6.0, 9.0, 12.0, 15.0, 18.0):
                        for g in ((1, 2) if dst == "active" else (1,)):
                            for bias in (0.25, 0.5, 0.75):
                                for delta in (None, dt / 2):
                                    for src in (4.5, 9.0):
                                        opt = pair_plan(
                                            m,
                                            slot_ps=dt,
                                            card=card,
                                            input_el=src,
                                            output_el=el,
                                            output_group=g,
                                            bias=bias,
                                            delta_ps=delta,
                                            demux=dst,
                                        )
                                        base = evaluate(m, "tree", slot_ps=dt, card=card)
                                        opt["delta_screen_fj_mac"] = (
                                            GAIN
                                            * (
                                                opt["mean_inverse_input_power"]
                                                - base["mean_inverse_input_power"]
                                            )
                                            + opt["rf_fj_mac"]
                                        )
                                        opt["delta_input_area_mm2"] = opt["area_mm2"] - base["area_mm2"]
                                        rows.append(opt)
            good = [r for r in rows if r["grouped_rms_intraword_amplitude"] < 0.015]
            front = []
            cost = float("inf")
            for r in sorted(good, key=lambda x: x["area_mm2"]):
                score = GAIN * r["mean_inverse_input_power"] + r["rf_fj_mac"]
                if score < cost - 0.001:
                    front.append(r)
                    cost = score
            key = f"m{m}-{card}"
            groups[key] = dict(
                trials=len(rows),
                admissible=len(good),
                pareto=front,
                at_180ps_minimum_delta_energy=min(
                    (r for r in good if r["spec"]["slot_ps"] == 180),
                    key=lambda r: r["delta_screen_fj_mac"],
                ),
            )
    (HERE / "input_pair.json").write_text(
        json.dumps(
            dict(
                engine="Clock-synchronous two-rail time division; rectified area and electronics at 50 ohms before loaded qualification.",
                groups=groups,
            ),
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    search()
