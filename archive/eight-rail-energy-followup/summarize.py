"""Build the two-stage comparison table from the archived forward replays."""
import csv
import json
from pathlib import Path
from statistics import mean

folder = Path(__file__).resolve().parent
columns = ["run", "seed", "vectors", "input", "stage", "weight_fj_mac", "rf_fj_mac",
           "input_pump_fj_mac", "row_pump_fj_mac", "additional_bias_fj_mac",
           "total_fj_mac", "full_field_rms", "min_local_gain_db"]
scale = 1000 / 1024**2

def read_rows(path):
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict):
        return
    data = raw.get("result", raw)
    settings = raw.get("params", data.get("options", {}))
    if raw.get("rejected"):
        return
    for index, stage in enumerate(data.get("stages", [])):
        input_pump = 0
        if raw.get("input_gain_diagnostics"):
            costs = raw["input_gain_diagnostics"][index]["input_pump_wall_pj"]
            input_pump = mean(costs) * scale if costs else 0
        total = stage.get("total_fj_including_bias", stage["fj_mac"])
        yield [str(path.relative_to(folder)), settings.get("seed"), settings.get("calls"),
               settings.get("challenge", "dense"), index + 1,
               stage["weight_pj"] * scale, stage["gate_pj"] * scale, input_pump,
               stage["restoration_pj"] * scale - input_pump, total - stage["fj_mac"],
               total, stage["whole_record_rms"], stage["min_local_gain_db"]]

if __name__ == "__main__":
    with (folder / "comparison.csv").open("w", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns)
        for path in sorted(folder.rglob("*.json")):
            writer.writerows(read_rows(path))
