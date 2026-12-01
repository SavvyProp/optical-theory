"""Keep an actual Codex proposer running against new numerical evidence until a campaign deadline."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from loaded_tradeoffs import review_front
from multiplier_area import DEFAULT_AREA_BUDGETS_MM2, fixed_area_metrics, matrix_capacity_by_budget


REPO = Path(__file__).resolve().parents[1]
FOCI = (
    "Spatial WDM: vary native mode count and teeth on every mode, with an equal-width single-mode control.",
    "Full-output Hankel/Toeplitz products, sums or factorizations. Compare the serial Hankel multiplier.",
    "Native-grid DFG or reciprocal frequency conversion; test unwanted conversions with simultaneous inputs.",
    "Multi-output or multi-column SFG; test the useful independent products on a shared guide.",
    "Four-wave mixing or Bragg scattering; count the reference, unwanted idlers and intermediate gain.",
    "A hybrid of primitives from different successful or informative earlier trials; also test a failure mode.",
    "Revisit a promising program at matched energy AND precision on unseen matrices, and revise its design.",
)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def ensure_spatial_controls(root, campaign):
    """Publish the geometry screen once so independent proposers see comparable evidence."""
    target = root / "spatial-wdm.json"
    if target.exists():
        return
    budgets = campaign.get("area_budgets_mm2", DEFAULT_AREA_BUDGETS_MM2)
    command = [sys.executable, "-B", str(REPO / "models/spatial_wdm_search.py"),
               "--modes", "1", "2", "4", "8", "--teeth", "8", "16", "32", "64", "--parallel-guides", "1", "2",
               "--budgets-mm2", *map(str, budgets), "--seed", str(campaign.get("seed", 17)),
               "--pitch-ghz", str(campaign.get("pitch_ghz", 25.)), "--span-thz", str(campaign.get("span_thz", 6.5)),
               "--tooth-cap", str(campaign.get("tooth_cap", 256)), "--output", str(target), "--if-absent"]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run(command, env=env, check=True)


def recent_controls(root):
    controls = []
    campaign = load(root / "campaign.json")
    budgets = campaign.get("area_budgets_mm2", DEFAULT_AREA_BUDGETS_MM2)
    spatial = root / "spatial-wdm.json"
    if spatial.exists():
        from spatial_wdm_search import spatial_matrix_capacity
        run = load(spatial)
        rows = run["rows"]
        selected = {}
        for ranking in run["fixed_area_rankings"]:
            indices = ranking["ranked_row_indices"]
            if indices:
                selected.setdefault(indices[0], []).append(f"packed throughput at {ranking['budget_mm2']} mm²")
        # Recompute from individual tested layouts to support pre-capacity campaign files.
        for budget in spatial_matrix_capacity(rows, budgets):
            for basis in ("complete_layout", "site_floor_only"):
                winner = budget[basis]
                if winner is not None:
                    selected.setdefault(winner["row_index"], []).append(
                        f"largest native matrix at {budget['budget_mm2']:g} mm² ({basis})")
        eligible = [i for i, row in enumerate(rows)
                    if row["complex_field_pass"] and row["within_pump_budget"] and row["density"]]
        def keep_densest(indices, reason):
            if indices:
                best = max(indices, key=lambda i: rows[i]["density"]["useful_tops_per_mm2"])
                selected.setdefault(best, []).append(reason)
                return best
        keep_densest(eligible, "intrinsic density")
        keep_densest([i for i in eligible if all(p["copies"] == 0 for p in rows[i]["density"]["fixed_area"])],
                     "intrinsic density among layouts exceeding all fixed budgets")
        modes = [i for i in eligible if rows[i]["native_port"]["spatial_modes"] > 1]
        keep_densest(modes, "intrinsic density among multi-mode layouts")
        single = [i for i in eligible if rows[i]["native_port"]["spatial_modes"] == 1]
        comparable_widths = {rows[i]["width"] for i in single}
        paired = keep_densest([i for i in modes if rows[i]["width"] in comparable_widths],
                              "multi-mode density at a width with a single-mode control")
        if paired is not None:
            keep_densest([i for i in single if rows[i]["width"] == rows[paired]["width"]],
                         "equal-width single-mode control")
        for i, reasons in selected.items():
            row = rows[i]
            controls.append(dict(worker=row["experiment"], width=row["width"], native_port=row["native_port"],
                                 independent_coefficients=row["width"]**2, parallel_guides=row["parallel_guides"],
                                 area_mm2=row["area"]["area_mm2"], area_lower_bound_mm2=row["area"]["area_lower_bound_mm2"],
                                 rate_gvec_s=row["schedule"]["rate_gvec_s"], density=row["density"],
                                 selected_for=reasons, scope=row["evidence"], file=str(spatial)))
    for path in sorted((root / "numerical").glob("*/trials.jsonl")):
        with path.open("rb") as inp:
            inp.seek(max(0, inp.seek(0, os.SEEK_END) - 65000))
            sample = inp.read().splitlines()
        for line in reversed(sample):
            try:
                row = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            result = row.get("result", {})
            if result.get("energy_fj_mac") is None:
                continue
            footprint = row.get("footprint", {})
            control = dict(worker=path.parent.name, id=row["id"], width=row["dimension"],
                                 family=result.get("architecture"), energy_fj_mac=result["energy_fj_mac"],
                                 rms=result.get("rms"), guides=result.get("guides"),
                                 area_mm2=footprint.get("area_mm2"), area_status=footprint.get("area_status"),
                                 area_lower_bound_mm2=footprint.get("area_lower_bound_mm2"),
                                 scope=result.get("boundary"), spectral_caps=row.get("caps"))
            if result.get("rate_gvec_s"):
                area = footprint.get("area_mm2") or footprint.get("area_lower_bound_mm2")
                control["density"] = fixed_area_metrics(row["dimension"]**2, result["rate_gvec_s"], area or None,
                    area_complete=footprint.get("area_complete", False), budgets_mm2=budgets)
            controls.append(control)
            break
    native = root / "native-numerical" / "holdouts.jsonl"
    if native.is_file():
        # Keep representatives of low energy, high density and each packed
        # budget. An in-flight final line may be partially written.
        selected = {}
        panels = []
        matrix_candidates = []
        for line in native.read_text().splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            cost = row.get("energy_fj_mac_worst_stage")
            if cost is None or not row.get("area_complete"):
                continue
            panels.append(row)
            width = row["config"]["width"]
            if (row.get("native_output_teeth") == width and row.get("independent_evaluated_matrices", 0) >= 2
                    and row.get("pump_teeth", float("inf")) <= campaign.get("tooth_cap", 256)
                    and row.get("pump_span_thz", float("inf")) <= campaign.get("span_thz", 6.5)):
                matrix_candidates.append(dict(worker="native_optical_holdout", id=row["id"], width=width,
                    area_mm2=row["area_mm2"], area_complete=True, rate_gvec_s=row["rate_gvec_s"],
                    energy_fj_mac=cost, rms=row["two_stage_relative_field_rms"],
                    min_sampled_gain_db=row["minimum_projection_gain_db"], seed=row["seed"],
                    evidence="Two-stage native optical panel; nominal complete layout", file=str(native)))
            if row["minimum_projection_gain_db"] < 0 or row["two_stage_relative_field_rms"] > .10:
                continue
            density = fixed_area_metrics(width**2, row["rate_gvec_s"], row["area_mm2"], budgets_mm2=budgets)
            control = dict(worker="native_optical_holdout", id=row["id"], width=width, energy_fj_mac=cost,
                area_mm2=row["area_mm2"], density=density, rate_gvec_s=row["rate_gvec_s"],
                rms=row["two_stage_relative_field_rms"], min_sampled_gain_db=row["minimum_projection_gain_db"],
                seed=row["seed"], scope="One independent loaded panel; check scenario and other seeds.")
            scores = {"energy": -cost, "density": density["useful_tops_per_mm2"]}
            scores.update({p["budget_mm2"]: p["useful_tops"] for p in density["fixed_area"] if p["copies"]})
            for metric, value in scores.items():
                if metric not in selected or value > selected[metric][0]:
                    selected[metric] = value, control
        for _, control in selected.values():
            if control not in controls:
                controls.append(control)
        for budget in matrix_capacity_by_budget(matrix_candidates, budgets):
            leader = budget["complete_layout"]
            if leader is not None:
                controls.append(dict(leader, selected_for=f"largest native matrix at {budget['budget_mm2']:g} mm²"))
        candidates=[r for r in review_front(panels) if r["minimum_projection_gain_db"]<0]
        for row in sorted(candidates,key=lambda r:r["energy_fj_mac_worst_stage"])[:8]:
            controls.append(dict(worker="loaded_tradeoff",id=row["id"],width=row["config"]["width"],
                probe=row.get("holdout"),rms=row["two_stage_relative_field_rms"],area_mm2=row["area_mm2"],
                energy_fj_mac=row["energy_fj_mac_worst_stage"],min_sampled_gain_db=row["minimum_projection_gain_db"],
                gain_shortfall_db=max(0.,-row["minimum_projection_gain_db"])))
    return controls


def brief(root, directory, index, history):
    semantic = root / "semantic"
    research = sorted((p for p in semantic.glob("*/*.json") if p.stat().st_size < 2_000_000),
                      key=lambda p: p.stat().st_mtime, reverse=True)
    prior = [{k: r.get(k) for k in ("round", "name", "finding", "status", "directory")} for r in history[-5:]]
    campaign = load(root / "campaign.json")
    deadline = campaign["deadline_utc"]
    budgets = campaign.get("area_budgets_mm2", DEFAULT_AREA_BUDGETS_MM2)
    return f"""You are the live architecture proposer in a time-bounded optical multiplier campaign ending {deadline}.
Start now and complete ONE new, testable architecture or substantive physics/compiler revision in this round.
Your writable working directory is {directory}. The shared repository is {REPO}.
Read {root/'research-brief.md'}, the most relevant archived work and at least one relevant prior numerical result.
Latest semantic artifacts: {json.dumps([str(p) for p in research[:8]])}.
Recent verified-or-failed proposer rounds: {json.dumps(prior)}.
Live numerical examples (screening only): {json.dumps(recent_controls(root))}.
Round {index} exploration focus: {FOCI[(index-1)%len(FOCI)]}
Use prior feedback, try to disprove an idea, then improve it. Test independent arbitrary signed dense
W times X, including B=1 and multiple independent columns; count R*K*B useful MACs. Preserve both optical
quadratures and the native comb at a usable link gain. Price fresh weights as the primary case;
reuse of a shared W across columns is optional. Distinguish emitted frequency products from useful MACs.
Keep the serial repeated-Hankel design and other credible controls comparable at the same size and pitch.
TTT has no special role here. Above 10 fJ/MAC is a valid result. Report uncertainty, incoming weights,
outputs, gain/precision, tooth budget, useful guide visits, installed parts and omitted energy rails.
Treat loaded gain shortfall as a continuous tradeoff in the shortlist. A small deficit
such as −0.088 dB merits testing even if the sampled RMS also needs improvement. Report
both measurements separately; test any proposed amplifier trim with its noise, saturation
and energy cost before claiming restored gain. The shared-weight two-tone Fourier reference
is {REPO/'results/multiplier-area-1h/semantic/compact-fourier/tight-003.json'}.
Explore native inputs comprising multiple spatial modes with multiple WDM teeth per mode. Specify and retain
the same coordinate map, optical field scale, phase, polarization and timing on the output. Verify every
cross-mode block of a fresh arbitrary matrix and hand all optical output modes to an independent second stage.
Compare with a one-mode control of the same total width. Vary both dimensions and include widths beyond
64 when the mode-by-frequency product supports them. Charge every fanout, coherent reduction, switch,
return and adapter, including mode mixing and synchronization. Use models/spatial_wdm_search.py for
the registered conditional block DFG ring screen. Other topologies need a matched physical model.
Maximize useful TOPS/mm² and useful packed TOPS on fixed areas {list(budgets)} mm². Retain designs
larger than any individual area target. At each budget give the number of complete copies that fit,
idle area, and sustained useful TOPS for simultaneously supplied independent native vectors.
Also maximize the native N of one arbitrary dense N×N matrix within each area. Explore widths
above the current leader. Report N, its N² independent coefficients, the area of one instance,
the scheduled rate and its loaded gain and error evidence. Credit a larger composed layout only
when its cross-block paths implement the full matrix. Separate nominal layouts from site-only bounds.
Use dedicated sites for optics, gain dies, native delays, chip-side fiber interfaces and exclusive routing.
Neighboring multipliers may occupy unused standalone placement space. Put weight-reuse loops in external
fiber by default and specify where their filters, write couplers, phase trims and switches reside.
Keep off-chip hardware, pump coupling loss and replenishment energy in the system ledger.
Record the optimistic packed site lower bound, unpriced interfaces and routing, and any standalone die
envelope separately. Use design/fourier64-direct-dfg/README.md for a worked fiber-boundary comparison.
Compare useful TOPS (two real operations per useful MAC) per mm² as well as absolute area, labeling bounds and matching width,
precision and gain when evidence permits. Use the 8-branch and 2-branch Fourier controls in
design/fourier-mvm-64.md and results/multiplier-3h/post-window-width/fourier64-two-branch-footprint.json.
Apply the README's sublinear physical part-count requirement. Give the count law for each device family,
including internal couplers and any per-tooth hardware, and the reuse policy and resulting rate and bandwidth.
The prepared weight-comb source is external to the multiplier footprint and part count. Treat linear
replication inside the multiplier as a failed scaling choice and unknown on-stage counts as unverified.
Use the local scientific Python {sys.executable} with OPENBLAS_NUM_THREADS=1 and -B.
Within the first few minutes implement a short probe.py in your round directory and RUN it inside
your sandbox, writing measurements.json with a rows list of numerical results and settings/seed.
Keep the first experiment bounded, then improve it if time allows. For each distinct layout include
area_mm2 (null if unknown), area_kind ("assembly", "lower_bound", or "unknown"), an itemized area
ledger or a specific reference to one, and physical scope of the estimate. For unimplemented optics explicitly label algebraic
or conditional results. Do not launch agents, install packages, fetch remote data, touch other files or
schedule jobs. Write conclusion.json immediately after the probe, with the seven nonempty string fields
name, family, parent, construction, falsifier, finding, next_test. End with this same JSON object.
A concrete failure with a tested physical cause is useful. One bounded result is sufficient.
"""


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


def pursue(root):
    campaign = load(root/"campaign.json")
    deadline = datetime.fromisoformat(campaign["deadline_utc"]).timestamp()
    folder = root/"agent-rounds"
    folder.mkdir(exist_ok=True)
    with (folder/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        history = [load(p) for p in sorted(folder.glob("round-*/receipt.json"))]
        index = max((int(p.name.split("-")[1]) for p in folder.glob("round-*")), default=0)

        def status(state):
            save(folder/"status.json", dict(state=state, updated_utc=now(), deadline_utc=now_deadline,
                 current_round=index, receipts=len(history),
                 statuses=dict(Counter(r["status"] for r in history))))

        now_deadline = datetime.fromtimestamp(deadline, timezone.utc).isoformat(timespec="seconds")
        if time.time() < deadline:
            ensure_spatial_controls(root, campaign)
        while time.time() < deadline:
            index += 1
            directory = folder/f"round-{index:04d}"
            directory.mkdir()
            prompt = brief(root, directory, index, history)
            (directory/"brief.txt").write_text(prompt)
            answer = directory/"response.json"
            started = now()
            status("proposing")
            command = ["codex","exec","-c",'model_reasoning_effort="medium"',"--ephemeral","--sandbox","workspace-write",
                       "-C",str(directory),"--color","never","--output-last-message",str(answer),"-"]
            env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
            rc = None
            timed_out = False
            with (directory/"client.log").open("w") as log, (directory/"brief.txt").open() as source:
                proc = subprocess.Popen(command, stdin=source, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True, env=env, cwd=directory)
                try:
                    rc = proc.wait(timeout=max(.1, min(600., deadline-time.time())))
                except subprocess.TimeoutExpired:
                    timed_out = True
                finally:
                    stop(proc)
            record = dict(round=index, directory=str(directory.relative_to(root)), started_utc=started,
                          finished_utc=now(), client_exit=rc, deadline_or_round_timeout=timed_out)
            try:
                conclusion = directory / "conclusion.json"
                response = load(conclusion if conclusion.is_file() else answer)
                keys = ("name","family","parent","construction","falsifier","finding","next_test")
                if not all(isinstance(response.get(k), str) and response[k].strip() for k in keys):
                    raise ValueError("incomplete architecture response")
                record.update({k: response[k] for k in keys})
                data = load(directory/"measurements.json")
                if not (directory/"probe.py").is_file() or not isinstance(data.get("rows"),list) or not data["rows"]:
                    raise ValueError("missing executable probe or numerical rows")
                record.update(status="proposal_with_numerical_evidence", measurement_rows=len(data["rows"]))
            except (OSError, ValueError, AttributeError, TypeError) as err:
                record.update(status="incomplete_attempt", reason=str(err))
            save(directory/"receipt.json",record)
            history.append(record)
            status("iterating")
            if rc != 0 and not timed_out:
                time.sleep(max(0.,min(30., deadline-time.time())))
        status("finished")


def final_report(root):
    """After the deadline and audit, have a separate reader compare the complete evidence."""
    report = root / "comparison.md"
    if report.is_file():
        return
    with (root / ".comparison-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if report.is_file():
            return
        state_path = root / "comparison-status.json"
        deadline = datetime.fromisoformat(load(root / "campaign.json")["deadline_utc"]).timestamp()
        save(state_path, dict(state="waiting_for_audit", updated_utc=now()))
        while time.time() < deadline + 7200:
            numeric = load(root / "campaign.json")["status"]
            agent_path = root / "agent-rounds/status.json"
            semantic = load(agent_path).get("state") if agent_path.exists() else None
            if time.time() >= deadline and numeric in {
                "numerically_audited", "validation_interrupted", "numerical_interrupted"
            } and semantic == "finished":
                break
            time.sleep(30)
        budgets = load(root / "campaign.json").get("area_budgets_mm2", DEFAULT_AREA_BUDGETS_MM2)
        prompt = f"""Write the final technical comparison for this time-bounded general optical
matmul campaign. Work read-only in {root}. Read research-brief.md, campaign.json, README.md,
numerical/verification-summary.json and numerical/verified.csv, spatial-wdm.json, agent-rounds/round-*/receipt.json
and the semantic proposals. Use short local Python summaries for large files. Verify the number
of evaluated settings, independent tests, architecture revisions and completed model sessions.
Check final state and say if the search, audit, or any checks were interrupted.
Compare fresh arbitrary W times X, single-vector and independent columns. Give a matched
comparison of representative design families including the original repeated Hankel product,
multi-row SFG and DFG/FWM. Quantify energy, useful MACs per traversal and installed guide,
precision, tooth and idler limits and usable loaded gain wherever the files actually support it.
Keep low-energy or compact designs with a marginal negative gain in the tradeoff comparison.
Give the measured gain deficit, RMS and amplifier-trim evidence separately from verified net unity gain.
Compare packed on-chip area per multiplier with external fiber weight reuse. Identify chip-side
interface sites, dedicated routing, and the location and cost of loop conditioning. Keep any standalone
die envelope separate. Rank useful TOPS/mm² and whole-copy throughput at {list(budgets)} mm², retaining
designs larger than either budget in intrinsic density comparisons. Report real MACs at two operations each.
For each budget identify the largest tested native dense matrix on one layout, its independent coefficient
count, area, rate and quality evidence. Report complete area estimates and optimistic site floors
separately. Label a sweep endpoint as the largest sampled size. Parallel independent copies add throughput.
Identify optimistic upper bounds from incomplete areas. Compare native modes, WDM teeth per mode,
total width, physical cross-mode paths and direct multi-mode handoff at matched operating points.
Assess on-stage fabricated device counts as native width grows, starting at prepared optical ports. Flag any family with linear
or faster growth, and identify any missing counts that prevent verifying sublinear growth.
Identify architectural revisions driven by failed tests. Keep conductive/electronic regeneration,
ideal algebra, single-stage simulations, and fully loaded optical cascades identifiable. Do
not compare estimates with missing rails as complete system energy. Determine whether any
general-purpose candidate satisfies all constraints simultaneously. Give a concrete condition
or measurement that would change the ranking. Use concise Markdown with relative links to
the actual supporting local files. The final response itself will be saved as comparison.md.
Do not launch agents, install packages, contact external services, or write files."""
        pending = root / ".comparison-draft.md"
        for attempt in range(1, 4):
            save(state_path, dict(state="writing", attempt=attempt, updated_utc=now()))
            command = ["codex", "exec", "--ephemeral", "--sandbox", "read-only", "-C", str(root),
                       "--color", "never", "--output-last-message", str(pending), "-"]
            with (root / "comparison-client.log").open("a") as log:
                proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT,
                                        cwd=root, start_new_session=True, text=True)
                try:
                    proc.communicate(prompt, timeout=1200)
                except subprocess.TimeoutExpired:
                    pass
                finally:
                    stop(proc)
            if proc.returncode == 0 and pending.is_file() and pending.stat().st_size > 200:
                pending.replace(report)
                save(state_path, dict(state="finished", updated_utc=now(), report=report.name))
                return
            time.sleep(10)
        save(state_path, dict(state="comparison_interrupted", updated_utc=now(),
                              details="See comparison-client.log and the numerical and architecture files."))


def review_unfinished(root):
    """Recover measured evidence when a proposer exhausted its time before writing a conclusion."""
    folder = root / "agent-rounds"
    dest = root / "semantic" / "reviewed-rounds"
    dest.mkdir(parents=True, exist_ok=True)
    deadline = datetime.fromisoformat(load(root / "campaign.json")["deadline_utc"]).timestamp()
    with (dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            for receipt in sorted(folder.glob("round-*/receipt.json")):
                source = receipt.parent
                output = dest / (source.name + ".json")
                if output.exists() or load(receipt).get("status") != "incomplete_attempt":
                    continue
                if not (source / "probe.py").is_file() or not (source / "measurements.json").is_file():
                    continue
                data = load(source / "measurements.json")
                if not data.get("rows"):
                    continue
                prompt = f"""A previous optical architecture session in {source} ran its numerical
probe and timed out before writing its conclusion. Read its brief.txt, probe.py and
measurements.json using small read-only summaries. Summarize the ACTUAL design and selected
matched results with numbers, scope and failure conditions. Do not rerun code, develop new
designs, or change files. Use at most two minutes. Return a single JSON object with string
fields name, family, parent, construction, falsifier, finding, next_test. A later session
will see your summary and the original numerical evidence."""
                pending = dest / (source.name + ".tmp")
                command = ["codex", "exec", "-c", 'model_reasoning_effort="medium"',
                           "--ephemeral", "--sandbox", "read-only", "-C", str(source), "--color", "never",
                           "--output-last-message", str(pending), "-"]
                with (dest / (source.name + ".log")).open("a") as log:
                    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log,
                                            stderr=subprocess.STDOUT, cwd=source,
                                            start_new_session=True, text=True)
                    try:
                        proc.communicate(prompt, timeout=150)
                    except subprocess.TimeoutExpired:
                        pass
                    finally:
                        stop(proc)
                try:
                    rec = load(pending)
                    keys = ("name", "family", "parent", "construction", "falsifier", "finding", "next_test")
                    if not all(isinstance(rec.get(k), str) and rec[k].strip() for k in keys):
                        continue
                except (OSError, ValueError, AttributeError):
                    continue
                rec.update(status="independent_summary_of_measured_unfinished_round",
                           source=str(source.relative_to(root)), measurement_rows=len(data["rows"]),
                           reviewed_utc=now())
                save(output, rec)
            if (folder / "status.json").exists() and load(folder / "status.json")["state"] == "finished":
                return
            if time.time() >= deadline + 300:
                return
            time.sleep(20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign",type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--final-report", action="store_true",
                       help="Wait for the search and independent audit, then write comparison.md.")
    modes.add_argument("--review-unfinished", action="store_true",
                       help="Preserve measured proposer rounds interrupted before their final response.")
    args = parser.parse_args()
    campaign = args.campaign.resolve()
    if args.final_report:
        final_report(campaign)
    elif args.review_unfinished:
        review_unfinished(campaign)
    else:
        pursue(campaign)
