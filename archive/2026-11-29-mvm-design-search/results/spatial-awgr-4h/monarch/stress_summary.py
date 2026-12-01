"""Collect directly simulated sensitivities without changing out-of-sample rankings."""
from datetime import datetime, timezone
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
END = datetime(2026, 11, 28, 10, 9, 3, tzinfo=timezone.utc)


def read(name):
    rows = [json.loads(line) for line in (HERE / name).open() if line.strip()]
    return [r for r in rows if "utc" not in r or datetime.fromisoformat(r["utc"]) <= END]


def optical_row(row):
    result = row.get("result", row)
    if "failed" in result:
        return {"case": row["case"], "failed": result["failed"]}
    stage = result["stage"]
    return {
        "case": row["case"],
        "vectors": result.get("calls"),
        "seed": result.get("seed", row.get("seed")),
        "core_fJ_per_MAC": [s.get("core_fJ_per_real_MAC", s.get("core_fJ_per_MAC")) for s in stage],
        "full_field_rms": [s.get("full_field_rms", s.get("ratio_full_field_rms")) for s in stage],
        "minimum_local_gain_dB": [s["min_local_gain_db"] for s in stage],
        "program_support": result.get("program_support", result.get("source_support")),
    }


def main():
    panels = {}
    for name in ("AWGR-order-drift", "folded-iq-material-v2", "twin-material-pilot-v2",
                 "same-mode-head-pilot", "same-mode-fold", "measured-pitch-panel",
                 "serialized-local-pilot", "512-read-iq", "fwm-complex-holdouts", "late-exploratory-holdouts"):
        panels[name] = [optical_row(r) for r in read(name + ".jsonl")]
    for row, raw in zip(panels["serialized-local-pilot"], read("serialized-local-pilot.jsonl")):
        row.update({k: raw["layout"][k] for k in ("physical_guides", "estimated_area_mm2", "useful_TOPS")})
    for row, raw in zip(panels["512-read-iq"], read("512-read-iq.jsonl")):
        row["last_64_real_reads"] = [s["read_windows"][-1] for s in raw["result"].get("stage", [])]
    panels["A64_fiber_interleave"] = []
    for row in read("pipeline-panel.jsonl"):
        if row["case"].startswith("U1 lap200.0 p2"):
            r = optical_row(row)
            r["reservoirs"] = [s["reservoir_copies"] for s in row["result"].get("stage", [])]
            panels["A64_fiber_interleave"].append(r)
    panels["A64_eight_stage"] = [
        {"case": r["case"], "seed": r["seed"], "full_field_rms": [s["full_RMS"] for s in r["stage"]],
         "minimum_local_gain_dB": [s["min_local_clean_gain_dB"] for s in r["stage"]]}
        for r in read("eight-stage.jsonl")
    ]
    panels["I_Q_eight_stage"] = [
        {"case": r["case"], "kind": r["kind"], "seed": r.get("seed"), "failed": r.get("failed"),
         "full_field_rms": [s["full_field_rms"] for s in r.get("stage", [])],
         "minimum_local_gain_dB": [s["worst_sample_local_gain_db"] for s in r.get("stage", [])]}
        for r in read("eight-stage-iq.jsonl")
    ]
    panels["spontaneous_DFG"] = json.loads((HERE / "DFG-quantum-covariance.json").read_text())
    out = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "archived_slope": "0.032 / pJ includes the 4x archived conversion assumption in constant-coupling screens.",
        "normalization": "Two fresh normalized matrices in sequence. Fields include temporal, spatial and spectral leakage.",
        "AWGR_reference": "The 1.8 dB and -13 dB insertion/crosstalk pair came from a 200 GHz 8x8. At 25 GHz these values and repeatability across many FSRs are projected.",
        "BS_FWM_units": "The complex-dense FWM programs report per complex MAC at complex width 64. General 128-real matrices instead need two independently writable complex coefficients multiplying z and conj(z).",
        "seams": "Single fixed T/K seam in the common-frequency folded case. Switching a small number of physical guides across virtual sites adds link loss at every traversal.",
        "panels": panels,
    }
    dest = HERE / "sensitivity.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False))
    tmp.replace(dest)


if __name__ == "__main__":
    main()
