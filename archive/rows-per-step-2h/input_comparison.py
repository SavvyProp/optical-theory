"""Generate a matched cost and phase-tolerance accounting for each input circuit."""

from pathlib import Path
import json

import numpy as np

from input_active import WEIGHT, DEN
from input_basis import record
from input_pair import pair_plan
from input_polarization import example
from input_refine import replay_limit
from input_validation import frame_leakage, jitter_sensitivity
from input_replay import evaluate

HERE = Path(__file__).resolve().parent
DT = 167.5


def comp(m):
    ref = evaluate(m, slot_ps=DT)
    column_factor = float(np.mean(10 ** (np.array(ref["column_input_excess_db"]) / 10)))

    def row(family, n, dev, inv, rf, area, ports=0, pump=0.0, details=None):
        return dict(
            family=family,
            nl_sites=n,
            eo_sites=dev,
            additional_ports=ports,
            exposure_dB=float(10 * np.log10(inv * column_factor)),
            rf_fj_mac=rf,
            optional_extra_gain_pump_fj_mac=pump,
            input_area_mm2_dense=area[0],
            input_area_mm2_component=area[1],
            delta_matrix_input_RF_and_optional_gain_fj_mac=(inv - ref["mean_inverse_input_power"])
            * column_factor
            * WEIGHT
            / DEN
            + rf
            + pump,
            **(details or {}),
        )

    rows = []
    for family, extra in [
        ("tree", {}),
        ("fixed", dict(burst=4)),
        ("variable", dict(burst=1)),
        ("variable", dict(burst=4)),
        ("variable", dict(burst=8)),
        ("fiber_arms", dict(fiber_levels=1, fiber_interface_db=0.75)),
        ("fiber_tree", dict(fiber_interface_db=0.75)),
    ]:
        cfg = dict(m=m, family=family, slot_ps=DT, **extra)
        ip, area = (evaluate(**cfg, card=card) for card in ("low", "component"))
        details = dict(
            meta=extra,
            additional_data_fiber_length_m=ip["external_delay_length_mm"] / 1000,
            drivers=ip["rf_drivers"],
            input_loops=ip["input_loop_count"],
        )
        if family in ("tree", "variable", "fiber_arms") and (
            family != "variable" or extra["burst"] == 4
        ):
            details["finite_basis"] = record(cfg)
        details["phase_budget"] = jitter_sensitivity(cfg, sigma_phase=0.007, envelope_fs=1.0)
        if family in ("fixed", "variable"):
            details["old_field"] = frame_leakage(
                cfg, extinction_db=30.0, phase_bias_rad=0.005, amplitude_error=0.01
            )
        rows.append(
            row(
                family,
                0,
                ip["electrode_sites"],
                ip["mean_inverse_input_power"],
                ip["rf_fj_mac"],
                (ip["area_mm2"], area["area_mm2"]),
                ip["additional_data_fiber_ports"],
                details=details,
            )
        )
    pk = [pair_plan(m, slot_ps=DT, card=card, output_el=9.0) for card in ("low", "component")]
    rows.append(
        row(
            "two_rails_time_interleaved",
            0,
            12,
            pk[0]["mean_inverse_input_power"],
            pk[0]["rf_fj_mac"],
            [i["area_mm2"] for i in pk],
            details=dict(drivers=pk[0]["independent_rf_drivers"]),
        )
    )
    pol = [example(m, 1, spacing=DT, card=card) for card in ("low", "component")]
    rows.append(
        row(
            "two_rails_polarization",
            0,
            0,
            ref["mean_inverse_input_power"] + pol[0]["delta_matrix_input_screen_fj_mac"] * DEN / WEIGHT,
            0.0,
            [i["input_area_mm2"] for i in pol],
            details=dict(
                extra_PSR_sites=pol[0]["extra_PSR_sites"], static_condition=pol[0]["max_input_condition"]
            ),
        )
    )
    b = 4 if m == 64 else 8
    active_cfg = dict(m=m, burst=b, slot_ps=DT, electrode_mm=4.5, gain_db=2.0, length_mm=0.42)
    live = replay_limit(active_cfg, 371902)
    area = evaluate(m, "variable", burst=b, slot_ps=DT, card="component")
    rows.append(
        row(
            "active_return",
            8,
            8,
            live["projected_matrix_fj_mac"] * DEN / WEIGHT,
            live["rf_fj_mac"],
            (live["input_area_mm2"], area["area_mm2"] + 32.5424),
            16,
            live["additional_pump_fj_mac"],
            dict(
                meta=active_cfg,
                pump_ports=16,
                drivers=8,
                added_signal_rms=live["rms_extra_coordinate_error"],
                max_lap_signal_rms=live["worst_lap_rms"],
                peak_additional_pump_w=live["peak_additional_guide_pump_w"],
            ),
        )
    )
    return rows


def main():
    rows = {str(m): comp(m) for m in (64, 32)}
    result = dict(
        assumptions=dict(
            slot_ps=DT,
            issue_ns=6.7,
            dfg_length_mm=9.0,
            front_gain_db=9.5,
            low_card="archive couplers 0.04dB, guides 0.036dB/cm and 10-micron delay pitch",
            component_area="archive component-area dimensions, including 20-micron passive width",
            reference="1/sqrt(1056) section-entrance field in a lossless distribution; actual mean inverse power over chronological slots including native input-column deskew loss; no half-spectrum fanout",
            delta="Change from the m-matched eight-chip-tree with frozen 4.5618fJ matrix pump input and 1.2032 calibration exposure. RF and active return incident optical pump are charged. This is not total MVM energy.",
        ),
        rows=rows,
    )
    (HERE / "input_comparison.json").write_text(json.dumps(result, indent=1) + "\n")
    for a, b in zip(rows["64"], rows["32"]):

        def pair(k):
            return f"{a[k]:.2f} / {b[k]:.2f}"

        print(
            a["family"],
            a.get("meta"),
            pair("input_area_mm2_dense"),
            pair("input_area_mm2_component"),
            pair("exposure_dB"),
            pair("rf_fj_mac"),
            pair("delta_matrix_input_RF_and_optional_gain_fj_mac"),
            pair("optional_extra_gain_pump_fj_mac"),
        )


if __name__ == "__main__":
    main()
