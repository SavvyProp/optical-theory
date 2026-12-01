"""Publish an incremental, readable status report for the bounded multiplier campaign."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import math
import time
from pathlib import Path


def read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def publish(root, counters, offsets, best):
    run = read(root/"campaign.json")
    for file in sorted((root/"numerical").glob("*/trials.jsonl")):
        name = file.parent.name
        count = counters.setdefault(name, Counter())
        with file.open("rb") as stream:
            stream.seek(offsets.get(name,0))
            while True:
                line = stream.readline()
                if not line.endswith(b"\n"):
                    break
                offsets[name] = stream.tell()
                try:
                    row = json.loads(line)
                except ValueError:
                    count["unreadable"] += 1
                    continue
                r = row.get("result")
                if not isinstance(r, dict):
                    count["errors"] += 1
                    continue
                count["evaluations"] += 1
                config = row["config"].get("settings", row["config"])
                if (r.get("precision_basis","propagation") != "propagation" or not r.get("feasible")
                        or not r.get("universal") or r.get("rate_gvec_s") != 1.
                        or config.get("slope") != 1. or row["band_class"] != "6.5 THz"
                        or not math.isclose(config.get("input_headroom", 0.),math.sqrt(3))
                        or r.get("rms",1) > .1 or not math.isfinite(r.get("energy_fj_mac", math.inf))):
                    continue
                for cap in row["caps"]:
                    key = row["dimension"], cap
                    score = r["energy_fj_mac"]
                    if key not in best or score < best[key]["energy"]:
                        best[key] = dict(energy=score, family=r["architecture"], id=row["id"],
                                         rms=r["rms"], guides=r["guides"])
    candidates = []
    for p in (root/"semantic").glob("*/*.json"):
        if p.stat().st_size > 5_000_000:
            continue
        rec = read(p)
        if isinstance(rec,dict) and rec.get("name") and rec.get("falsifier"):
            candidates.append((p.stat().st_mtime,rec["name"],p.relative_to(root)))
    for p in (root/"agent-rounds").glob("round-*/receipt.json"):
        rec = read(p)
        if rec.get("status") == "proposal_with_numerical_evidence":
            candidates.append((p.stat().st_mtime,rec["name"],p.relative_to(root)))
    agent = read(root/"agent-rounds/status.json")
    totals = sum(counters.values(), Counter())
    state = run["status"]
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lines = ["# General optical matrix multiplication · three-hour search","",
        f"Updated {timestamp}. Search window {run['started_utc']} to {run['deadline_utc']}.",
        "",f"Numerical status **{state}**. The eight workers have logged "
        f"**{totals['evaluations']:,}** evaluated configurations and **{totals['errors']:,}** "
        "evaluation errors. This includes analytical controls and numerical propagation.",
        "",f"**{len(candidates)}** saved architecture proposals, revisions and reviews of measured "
        f"probes across the investigations and Codex sessions. The successive-session launcher is "
        f"**{agent.get('state','initializing')}** (round {agent.get('current_round',0)}). "
        "Each receipt distinguishes a completed proposal with numerical rows from an incomplete attempt.",
        "","The primary workload is arbitrary dense W×X. Each real R×K by K×B product receives "
        "RKB useful MACs. New weights and reuse across independent columns are distinct cost cases. "
        "[Brief](research-brief.md) · [Worker status](numerical/status.json) · [Successive agent rounds](agent-rounds/status.json)",
        ""]
    if (root / "comparison.md").is_file():
        lines += ["[Final comparison](comparison.md) · [Comparison status](comparison-status.json)", ""]
    if run.get("numerical_last_result_utc"):
        lines += [f"The last result from the shared eight-worker sweep was recorded at "
                  f"{run['numerical_last_result_utc']}. Its exit cause was not recorded. "
                  "The Hankel, SFG and DFG/FWM investigations continued to the deadline.", ""]
    lines += ["## Recent architecture evidence", ""]
    for _, title, p in sorted(candidates,reverse=True)[:14]:
        lines.append(f"- [{title}]({p})")
    if best:
        lines += ["","## Fresh-weight numerical screening","",
            "These single-stage screening results share 1× reference conversion, 1 Gvector/s, "
            "±√3 input headroom, ≤6.5 THz pump span and ≤10% dense RMS. Detector/writer "
            "models and all-optical cascades require separate handoff validation.",
            "","| Width | Pump cap | Lowest screened fJ/MAC | Guides | Dense RMS | Candidate |",
            "|---:|---:|---:|---:|---:|---|"]
        for (n,cap),p in sorted(best.items()):
            lines.append(f"| {n} | {cap} | {p['energy']:.2f} | {p['guides']} | "
                         f"{p['rms']:.2%} | {p['family']} ({p['id']}) |")
    audited = root/"numerical/verified.csv"
    if audited.exists():
        lines += ["","[Independent numerical validation](numerical/verified.csv) · "
                  "[Validation summary](numerical/verification-summary.json)"]
    tmp=root/"progress.tmp"
    tmp.write_text("\n".join(lines)+"\n")
    tmp.replace(root/"README.md")
    return run,agent


def watch(root):
    counters, offsets, best = {}, {}, {}
    with (root/".report-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            run, agent = publish(root,counters,offsets,best)
            if (run["status"] in ("numerically_audited","validation_interrupted","numerical_interrupted")
                    and agent.get("state")=="finished"):
                return
            deadline = datetime.fromisoformat(run["deadline_utc"]).timestamp()
            if time.time() >= deadline + 7200:  # leave the last truthful snapshot after an interrupted audit
                return
            time.sleep(45.)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    watch(parser.parse_args().root.resolve())
