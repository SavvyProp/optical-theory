"""Count completed search and holdout work using the shared UTC deadline."""
import datetime
import hashlib
import json
from collections import Counter
from pathlib import Path
import zlib

HERE = Path(__file__).resolve().parent
UTC = datetime.timezone.utc


def records(path):
    if path.suffix == ".gz":
        # Z_SYNC_FLUSH is issued after every physical comparison; a still-open
        # gzip stream has no footer until its final in-flight trial completes.
        raw = zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(path.read_bytes())
    else:
        raw = path.read_bytes()
    lines = raw.split(b"\n")
    return [json.loads(line) for line in lines[:-1] if line]


def load(filename):
    return json.loads((HERE / filename).read_text())


def main():
    now = datetime.datetime.now(UTC)
    campaign = load("../campaign.json")
    end = datetime.datetime.fromisoformat(campaign["deadline_utc"])
    boundary = min(now, end)
    workers = []
    for stub, jrnl, key in (("semantic-v3", "semantic-v3-trials.jsonl.gz", "t"),
                            ("semantic-v4", "semantic-v4-trials.jsonl", "utc")):
        state = load(stub + "-state.json")
        rr = records(HERE / jrnl)
        for z in rr:
            z["end_seconds"] = z[key] if key == "t" else datetime.datetime.fromisoformat(z[key]).timestamp()
        valid = [z for z in rr if z["end_seconds"] <= boundary.timestamp()]
        workers.append({"worker": stub, "journal": jrnl,
            "eligible_completed": len(valid), "accepted": sum("excluded" not in z and "failed" not in z for z in valid),
            "family_counts": Counter(z["family"] for z in valid),
            "started_utc": datetime.datetime.fromtimestamp(state["start"], UTC).isoformat(),
            "most_recent_eligible_utc": datetime.datetime.fromtimestamp(valid[-1]["end_seconds"], UTC).isoformat() if valid else None,
            "worker_exit_record": load(stub + "-completion.json") if (HERE / (stub + "-completion.json")).exists() else None})
    cohort = []
    for f in sorted(HERE.glob("*.jsonl")):
        if f.name.endswith("trials.jsonl"):
            continue
        rr = records(f)
        valid = [z for z in rr if "utc" in z and datetime.datetime.fromisoformat(z["utc"]) <= boundary]
        if valid:
            cohort.append({"journal": f.name, "rows_with_timestamps_in_window": len(valid),
                           "last_eligible_utc": valid[-1]["utc"], "total_completed_rows_currently_in_file": len(rr)})
    # Hash frozen candidate specs separately from live result files.
    pins = []
    for locked in load("frozen-family-index.json")["cohorts"]:
        data = (HERE / locked["lock"]).read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if digest != locked["sha256"]:
            raise ValueError(f"Frozen cohort was modified: {locked['lock']}")
        pins.append({"frozen": locked["lock"], "sha256": digest, "utc": locked["locked"]})
    pre = {key: load(f) for key, f in (("charts", "chart-status.json"),
                                      ("spectral", "wave-search-state.json"),
                                      ("physics", "physical-v2-state.json"),
                                      ("refinement", "refinement-v2-completion.json"))}
    numbers = {
        "integer_chart_proposals": pre["charts"]["trials"], "chart_feasible": pre["charts"]["accepted"],
        "stationary_spectral_screens": pre["spectral"]["trials"],
        "physical_v2_trials": pre["physics"]["trials"],
        "loaded_refinement_v2_retained": pre["refinement"]["retained_records"],
        "loaded_refinement_v2_accepted": pre["refinement"]["accepted"],
    }
    out = {"captured_utc": now.isoformat(), "campaign_end_utc": end.isoformat(),
           "digest_covers_through_utc": boundary.isoformat(), "window_closed": now >= end,
           "workers": workers, "earlier_screen_counts": numbers, "frozen_sets": pins,
           "independent_and_sensitivity_journals": cohort,
           "search_semantics": "Integer and spectral proposals are screening, not independent dynamical trials. The adaptive nonlinear search mutates observed family elites separately for fresh and repeated W. All reported physical results are simulations."}
    dest = HERE / "run-digest.json"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, indent=1, allow_nan=False))
    tmp.replace(dest)


if __name__ == "__main__":
    main()
