"""Collect complete two-matrix results and price each circuit on identical area cards."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean

from area import occupied

HERE = Path(__file__).resolve().parent
ENERGY = ("matrix_fj", "input_amp_fj", "output_amp_fj", "native_gate_rf_fj",
          "input_replay_rf_fj", "input_replay_pump_fj","output_reassembly_rf_fj")


def summarize(path):
    path=Path(path).resolve()
    record = json.loads(path.read_text())
    spec = record["spec"]
    s = record["archive_settings"]
    stages = record["stages"]
    if len(stages) != 2 or record["status"] != "ok":
        raise ValueError(f"Incomplete optical replay in {path}")
    dense, component = (occupied(record, key) for key in ("low", "component"))
    if "nonlinear_guides" in record and dense["matrix_plus_amplifier_guides"] != record["nonlinear_guides"]:
        raise ValueError(f"Installed nonlinear guide inventory disagrees in {path}")
    if dense["pump_ports"] != record["pump_interfaces"]:
        raise ValueError(f"External pump feed and return count disagrees in {path}")
    ledger = {key: mean(stage.get(key,0.) for stage in stages) for key in ENERGY}
    total = record["mean_total_fj"]
    if abs(total-sum(ledger.values())) > 1e-6:
        raise ValueError(f"Energy ledger does not balance in {path}")
    other = total-ledger["matrix_fj"]
    issue = record["matched_issue_ns"]
    ip, op = record["input_plan"], record["output_plan"]
    return dict(
        result=str(path.relative_to(HERE)), m=spec["m"], steps=1024//spec["m"],
        guide_paths=record["matrix_guides"]//8, matrix_dfg=record["matrix_guides"],
        amplified_guides=dense["matrix_plus_amplifier_guides"], eo_sites=dense["electrooptic_sites"],
        mirror=spec.get("mirror",False), input_replay=ip["family"], burst=ip["burst"],
        input_loops=ip["input_loop_count"], output_mode=spec["output"].get("mode","interleaver"),
        output_router=spec["output"].get("router","mzi") if spec["m"]!=128 else "fixed",
        offset_stride=spec.get("schedule",{}).get("offset_stride",1),
        external_output_levels=spec.get("schedule",{}).get("fiber_levels",0),
        seed=spec["seed"], vectors_per_matrix=spec["calls"], challenge=spec.get("challenge","dense"),
        integration_nodes=s["nodes"], length_mm=s["length"], material=s["material"],
        assumed_weight_return_db=s["source_return"], uses=s["read_count"], photons=s["brightness"],
        hold_words=s["hold"], slot_ps=s["slot_ps"], gain_setting_db=s["gain"],
        **ledger, mean_fj=total, fresh_matrix_fj=other+mean(stage["cold_matrix_fj"] for stage in stages),
        long_reuse_fj=other+mean(stage["hot_matrix_fj"] for stage in stages),
        first_field_rms=record["one_stage_rms"], second_field_rms=record["two_stage_rms"],
        first_real_rms=record["logical_rms"][0], second_real_rms=record["logical_rms"][1],
        sampled_min_gain_db=record["worst_local_gain_db"],
        matrix_peak_w=max(stage["matrix_peak_w"] for stage in stages),
        amplifier_peak_w=max(stage["amp_peak_w"] for stage in stages),
        train_ns=record["minimum_slot_train_ns"], issue_ns=issue, useful_tops=record["matched_tops"],
        modeled_w=total*1024**2*1e-6/issue,
        occupied_dense_mm2=dense["area_mm2"], occupied_component_mm2=component["area_mm2"],
        useful_tops_per_dense_mm2=dense["tops_per_mm2"], dense_weight_parameters_per_mm2=1024**2/dense["area_mm2"],
        full_units_at_50_dense_mm2=dense["full_units_at_50_mm2"], full_units_at_100_dense_mm2=dense["full_units_at_100_mm2"],
        pump_ports=dense["pump_ports"], extra_data_ports=dense["additional_data_fiber_ports"],
        edge_square_min_mm2=dense["four_edge_square_minimum_mm2"],
        replay_source=record.get("source_sha256",{}).get("system_replay.py","pre-fingerprint"),
    )


def results():
    for directory in (HERE/"replay/results", HERE/"joint/results", HERE/"frontier/results",
                      HERE/"matched/results",HERE/"output_demux/results"):
        for path in sorted(directory.glob("*.json")):
            if not path.name.endswith(".progress.json"):
                yield summarize(path)
    for path in sorted((HERE/"calibration").glob("*-result.json")):
        yield summarize(path)


def main():
    rows = list(results())
    with (HERE/"system-comparison.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "completed full replays through",datetime.now(timezone.utc).isoformat())


if __name__ == "__main__":
    main()
