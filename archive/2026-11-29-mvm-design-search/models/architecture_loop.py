"""Ask a specific Codex session to revise optical architectures between simulations."""
import argparse
import csv
import fcntl
import json
import math
import os
import shlex
import subprocess
import sys
from pathlib import Path

from architecture_screen import (EXPERIMENTS, GROUPED_CIRCULAR, SPATIAL_EXPERIMENT, compare_on_targets,
                                 proposal_areas, proposal_ports, screen)
from multiplier_area import DEFAULT_AREA_BUDGETS_MM2
from native_gain import validate_gain_budgets
from ttt_pump_workload import add_workload_arguments, workload_options


def save(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def save_json(path, value):
    save(path, json.dumps(value, indent=2, allow_nan=False) + "\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def round_dir(run, number):
    return run / f"round-{number:03d}"


def pending_round(run, rounds):
    return next((n for n in range(1, rounds + 1)
                 if not (round_dir(run, n) / "result.json").is_file()), None)


def study_evidence(path):
    """Supply cohort winners and the original family data to the semantic proposer."""
    best = {}
    with (path / "verified.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if float(row["worst_dense_rms"]) > .1:
                continue
            family, energy = row["family"], float(row["energy_fj_mac"])
            for cap in row["caps"].split(","):
                key = (int(row["dimension"]), int(cap), float(row["slope"]), float(row["rate_gvec_s"]),
                       float(row["input_headroom"]), row["band_class"], float(row["data_pitch_ghz"]))
                if key not in best or energy < best[key]["energy_fj_mac"]:
                    best[key] = dict(id=row["id"], family=family, dimension=key[0], tooth_cap=key[1],
                                     slope=key[2], rate_gvec_s=key[3], input_headroom=key[4],
                                     pump_band=key[5], data_pitch_ghz=key[6], energy_fj_mac=energy,
                                     dense_rms=float(row["worst_dense_rms"]), pump_teeth=int(row["source_teeth"]))
    return dict(source=str((path / "verified.csv").resolve()), dense_rms_limit=.1,
                lowest_energy_within_each_cohort=[best[k] for k in sorted(best)])


def prior_round_evidence(path):
    """Keep the prior design and its qualifications available in a new search."""
    proposal = read_json(path / "proposal.json")
    result = read_json(path / "result.json")
    return dict(directory=str(path.resolve()), name=proposal["name"], native_ports=proposal.get("native_ports"),
                construction=proposal["construction"], status=result["status"],
                passes_field_spectrum_and_gain=result["passes_field_spectrum_and_gain"],
                passes_field_spectrum_gain_and_area=result.get("passes_field_spectrum_gain_and_area", False),
                largest_native_matrix_by_area=result.get("largest_native_matrix_by_area"),
                widths=[c["width"] for c in result["widths"]])


def make_request(run, settings, number):
    directory = round_dir(run, number)
    directory.mkdir(exist_ok=True)
    path = directory / "request.md"
    if path.exists():
        return path
    submission = directory / "answer.json"
    command = shlex.join([sys.executable, str(Path(__file__).resolve()), "submit", str(run),
                          "--round", str(number), "--proposal", str(submission)])
    area_targets = settings.get("area_budgets_mm2", DEFAULT_AREA_BUDGETS_MM2)
    brief = [
        f"# Optical MVM architecture proposal {number} of {settings['rounds']}",
        "Read the repository README and the relevant archived designs. Propose one full-width, "
        "size-parametric architecture for a fresh arbitrary signed-real matrix. Explain what "
        "changes in the physics or representation and what observation would falsify it. "
        "Track useful work per nonlinear guide, total parts and visits, electrical fJ/MAC and precision. "
        "Apply the README's sublinear physical part-count requirement to every device family. "
        "Give count laws versus native width, the branch/reuse policy, and the resulting rate and bandwidth limits. "
        "Count per-tooth hardware inside the multiplier. The prepared weight-comb source is external. "
        f"Maximize useful TOPS/mm² and packed useful TOPS on each fixed area {list(area_targets)} mm². "
        "Also maximize the native width N of a single programmable arbitrary dense N×N MVM on each "
        "area. Report N² independent weights, the space needed for one complete instance, vector "
        "rate and evidence for gain and precision. Separate complete layout estimates from optimistic "
        "site floors. Independent replicas increase throughput and leave native matrix width unchanged. "
        "Count whole copies at the sustained completed-vector rate. Retain larger designs for their "
        "intrinsic density, including zero copies on a given budget. Give a matched footprint ledger for "
        "device sites including gain dies, optical delay and storage, routing and clearance. Use the "
        "prepared optical port boundary, state the width and rate, and report useful MAC/s/mm². "
        "Mark any partial estimate as a lower bound and leave missing area unverified. "
        "Flag missing on-stage device counts or linear replication. "
        "Consider native inputs and outputs with one or multiple spatial modes, each carrying a frequency "
        "comb. Search both mode count and teeth per mode as matrix width grows. The emitted set of combs "
        "must directly feed an identical stage on the same ordered (mode, tooth) coordinates, pitch, "
        "phase, polarization, envelope and per-coordinate brightness. Price inter-mode routing, coherent "
        "reduction, crosstalk, per-port hardware and any converter. Compute and verify off-diagonal "
        "cross-mode blocks on independently supplied dense matrices. Identify any receiver, writer, "
        "gain, translation or clocking required. For a cascade candidate, cover the worst loaded "
        "native tooth's loss with at least 0 dB net available power gain relative to the intended Wx. "
        "Retain promising designs with negative sampled gain for optimization. Report the continuous "
        "dB shortfall and field RMS separately and retest any added trim under load. "
        "Operate at unity field scale, account for amplifier saturation, noise and electrical power, "
        "and include restoration in the energy ledger once. State the operating range and evidence. "
        "A powered converter or native comb writer can supply restoration. Identify any O/E/O path.",
        f"Sample widths {settings['widths']}. Pump ceiling {settings['tooth_cap']} teeth, "
        f"pitch {settings['pitch_ghz']} GHz, usable span {settings['span_thz']} THz. "
        "A design without a loaded gain budget remains unverified for cascading, even if its algebra passes. "
        "Rate physical handoff, cascade precision and complete-stage energy separately.",
        "10 fJ per useful real MAC is a viability reference. Retain candidates above it. "
        "Compare at the same native width, fresh supplied matrix, optical port brightness, "
        "precision, source limits and vector rate. Give pJ per completed vector, electrical "
        "fJ per useful MAC, total guide visits, installed guides at that rate and useful MAC/s "
        "per installed guide. Show how these quantities change when width doubles, and the "
        "best points each architecture can reach under the same pump-tooth and bandwidth caps. "
        "State other hardware needed, any unpriced rails and the scope of every estimate. "
        "Use a matched energy ratio only for comparable models.",
        "Price both a fresh programmed MVM and repeated MLP calls with resident pumps. Use distinct "
        "physical layer, head, core and mask slots. For the same program charge its cold fill, "
        "nonlinear depletion and complete optical return loss up to the next use. Charge every MVM's "
        "signal restoration. Track matrix versions across TTT writes, frozen projections across "
        "model passes, and fixed reference pumps separately. State the elapsed trips, coherent "
        "mode fidelity, wall cost of refill and controls, and any unverified return optics.",
    ]
    if settings.get("pump_workload"):
        brief.append("Use these conditional repeated-read assumptions for the comparison: "
                     + json.dumps(settings["pump_workload"]) + ". The loss is power dB per complete "
                     "pump round trip. Score the actual schedule separately if its revisit interval differs.")
    if number == 1:
        if settings.get("prior_round"):
            prior = settings["prior_round"]
            brief.extend(["Continue from this completed round. Read its numerical result and "
                          "address a measured limitation in the proposed design.",
                          json.dumps(prior, indent=2)])
        else:
            brief.append("Starting evidence: the half-slot masked Hankel construction gives the correct "
                     "signed readout on a two-tooth swap, but cascading its unprojected optical fields "
                     "gives twice the desired amplitude. Full-slot Fourier cancellation is a control.")
        if settings["study"] is not None:
            brief.extend(["Historical single-stage estimates with different hardware assumptions. "
                          "These rankings have no common loaded gain qualification.",
                          json.dumps(settings["study"], indent=2)])
    else:
        previous = round_dir(run, number - 1)
        brief.extend(["Use the numerical feedback below to revise the construction, investigate a "
                      "failure or propose an alternative. Earlier rounds remain in the run directory.",
                      "Previous proposal", (previous / "proposal.json").read_text(),
                      "Independent evaluator output", (previous / "result.json").read_text()])
        comparison = previous / "scaling.json"
        if comparison.exists():
            brief.append(f"Review the matched energy, guide and width-doubling comparisons in {comparison}.")
    if settings.get("compare_repeated_hankel"):
        brief.append("Use the archived serial repeated-Hankel multiplier as a fixed comparison. "
                     "It feeds the selected idler back as the next data vector with a new "
                     "programmable Hankel factor per visit. Compare the same native widths "
                     "and source ceilings. Identify factor-generated tests and distinguish "
                     "archival operating points from the matched run.")
    brief.extend([
        "Submit a JSON object containing five nonempty strings: name, hypothesis, construction, "
        "falsifier, experiment. Available numerical screens: " + ", ".join(EXPERIMENTS) + ". "
        "Only use a screen if its implemented construction matches your proposal. For a new "
        "architecture, you may implement a new evaluator in models/architecture_screen.py via the "
        "usual repo workflow and check it against an independent reference before submitting. "
        "Preserve the common test inputs and thresholds. If a model is missing, give the idea a "
        "new experiment name and describe the needed test. It will be preserved as unmodeled.",
        "To declare the same native port on both sides, supply native_ports with one record per requested "
        "width, e.g. {\"width\":64,\"spatial_modes\":4,\"teeth_per_mode\":16}. Each record uses "
        "mode-major ordering with contiguous local tooth order, and width = spatial_modes * teeth_per_mode. "
        "Omitting the field selects the legacy single-mode WDM port. Explain the physical carriers and "
        "synchronization in construction. "
        f"Use {SPATIAL_EXPERIMENT} for the spatial block DFG ring. Each port may additionally specify "
        "parallel_guides (default 1, divides teeth_per_mode). See models/spatial_wdm_search.py for its schedule. "
        "Other multimode topologies can use their own experiment name.",
        "You can add gain_budgets to the proposal, one record per native width with a measured "
        "or modeled operating point. Use the schema in README.md under Identical optical data ports. "
        "Omit a record when the needed gain or load is unknown. The evaluator reports the missing "
        "evidence and required gain separately from algebraic precision. A round is a research "
        "record even when a design fails the constraints.",
        "You can add area_budgets, one record per native width, each with experiment, width, "
        "rate_gvec_s and a source explaining topology coverage at that rate. Supply footprint in "
        "the Fourier area-ledger format (devices and passive_delays dictionaries with all_sites_mm2, "
        "device_sites_mm2, passive_delay_sites_mm2, access_routing_and_separation_mm2 and "
        "photonic_allocation_including_bare_gain_dies_mm2). For partial optics give only "
        "area_lower_bound_mm2 in place of footprint. A complete nominal layout and loaded gain "
        "budget must describe the same ports and share a vector rate for a combined evidence check. "
        "For the spatial DFG ring, include spatial_modes and teeth_per_mode in every supplied area or gain "
        "record and parallel_guides when different from 1. "
        "An area bound gives optimistic density and packing estimates.",
        f"Write the JSON to {submission} and run the following command from the shared workspace.",
        command,
        "A saved result.json completes this round. If it already exists, skip this request.",
    ])
    save(path, "\n\n".join(brief) + "\n")
    return path


def dispatch(run, settings, *, resend=False):
    number = pending_round(run, settings["rounds"])
    if number is None:
        print(f"Completed {settings['rounds']} architecture rounds in {run}")
        return
    path = make_request(run, settings, number)
    receipt = path.parent / "queued.json"
    if settings["offline"] and not resend:
        print(f"Round {number} ready for the current session: {path}")
        return
    if receipt.exists() and not resend:
        print(f"Round {number} is already queued for {settings['thread']}")
        return
    if not settings["thread"]:
        raise ValueError("A Codex thread ID or exact name is required for queue delivery")
    message = (f"Optical MVM optimizer, round {number} of {settings['rounds']}. "
               f"Read {path} in the shared workspace, use the prior evidence, "
               "and submit one architecture as instructed there. "
               "If this round already has result.json, it is complete.")
    command = ["codex", "queue", "--thread", settings["thread"], "--message", message, "--resume"]
    if settings.get("remote"):
        command.extend(["--remote", settings["remote"]])
    if settings.get("remote_auth_token_env"):
        command.extend(["--remote-auth-token-env", settings["remote_auth_token_env"]])
    try:
        delivery = subprocess.run(command, cwd=Path(__file__).resolve().parents[1],
                                  capture_output=True, text=True, timeout=45)
        if delivery.returncode:
            raise OSError(delivery.stderr.strip() or f"codex queue exited {delivery.returncode}")
    except (OSError, subprocess.SubprocessError) as error:
        raise ValueError(f"Queue delivery unconfirmed for {path}. Retry with 'notify' or "
                         f"answer the saved request directly. {error}") from error
    save_json(receipt, {"thread": settings["thread"], "round": number,
                        "confirmation": delivery.stdout.strip(), "warning": delivery.stderr.strip()})
    if delivery.stderr.strip():
        print(delivery.stderr.strip(), file=sys.stderr)
    print(f"Queued round {number}. A proposal and its numerical result confirm completion.")


def validate_proposal(proposal):
    fields = {"name", "hypothesis", "construction", "falsifier", "experiment"}
    optional = {"native_ports", "gain_budgets", "area_budgets"}
    if not isinstance(proposal, dict) or not fields <= proposal.keys() or proposal.keys() - fields - optional:
        raise ValueError(f"Proposal requires {', '.join(sorted(fields))} and accepts optional {', '.join(sorted(optional))}")
    if any(not isinstance(proposal[k], str) or not proposal[k].strip() for k in fields):
        raise ValueError("Proposal fields must be nonempty text")
    budgets = validate_gain_budgets(proposal.get("gain_budgets", []))
    if any(item["experiment"] != proposal["experiment"] for item in budgets):
        raise ValueError("Each gain budget must describe the proposed experiment")
    proposal_areas(proposal.get("area_budgets"), proposal["experiment"])


def execute(args):
    run = args.run.resolve()
    manifest = run / "run.json"
    if args.action == "start":
        if not 1 <= args.rounds or not args.widths or any(w < 2 for w in args.widths):
            raise ValueError("Use at least one round and widths of at least two")
        if len(args.widths) != len(set(args.widths)):
            raise ValueError("Specify each sample width once")
        if (any(not math.isfinite(v) or v <= 0 for v in args.area_budgets_mm2) or
                len(set(args.area_budgets_mm2)) != len(args.area_budgets_mm2)):
            raise ValueError("Fixed-area budgets must be distinct positive finite values")
        if args.tooth_cap < 1 or not all(math.isfinite(v) and v > 0 for v in
                                         (args.pitch_ghz, args.span_thz)) or args.seed < 0:
            raise ValueError("Use positive optical budgets and a nonnegative seed")
        if not args.offline and not args.thread:
            raise ValueError("Specify --thread ID or run inside a Codex thread")
        if args.remote_auth_token_env and not args.remote:
            raise ValueError("--remote-auth-token-env needs --remote")
        run.mkdir(parents=True, exist_ok=True)
    elif not manifest.is_file():
        raise ValueError(f"No architecture run at {run}")
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == "start":
            if any(p.name != ".lock" for p in run.iterdir()):
                raise ValueError(f"Start needs an empty run directory. See 'status' or 'notify' for {run}")
            settings = dict(rounds=args.rounds, widths=args.widths, thread=args.thread,
                            area_budgets_mm2=args.area_budgets_mm2,
                            remote=args.remote, remote_auth_token_env=args.remote_auth_token_env,
                            compare_repeated_hankel=args.compare_repeated_hankel,
                            offline=args.offline, seed=args.seed, tooth_cap=args.tooth_cap,
                            pitch_ghz=args.pitch_ghz, span_thz=args.span_thz,
                            study=study_evidence(args.study) if args.study else None,
                            prior_round=prior_round_evidence(args.prior_round) if args.prior_round else None,
                            viability_reference_fj_per_useful_mac=10., pump_workload=workload_options(args))
            save_json(manifest, settings)
            return dispatch(run, settings)
        settings = read_json(manifest)
        pending = pending_round(run, settings["rounds"])
        if args.action == "notify":
            return dispatch(run, settings, resend=True)
        if args.action == "status":
            completed = settings["rounds"] if pending is None else pending - 1
            print(f"{completed}/{settings['rounds']} rounds completed")
            if pending:
                request = make_request(run, settings, pending)
                state = "queued" if (request.parent / "queued.json").exists() else "awaiting delivery"
                print(f"Round {pending} {state}: {request}")
            return
        if not 1 <= args.round <= settings["rounds"] or (pending and args.round > pending):
            raise ValueError("Submit the requested round in order")
        proposal = read_json(args.proposal)
        validate_proposal(proposal)
        ports = proposal_ports(proposal.get("native_ports"), settings["widths"])
        directory = round_dir(run, args.round)
        stored = directory / "proposal.json"
        if stored.exists() and read_json(stored) != proposal:
            raise ValueError("A different proposal is already recorded for this round")
        scaling = directory / "scaling.json"
        if (proposal["experiment"] == GROUPED_CIRCULAR and not scaling.exists() and
                all(port["spatial_modes"] == 1 for port in ports.values())):
            from mvm_scaling_comparison import comparison
            # Keep the configured cap alongside the published component-count sensitivities.
            caps = sorted({settings["tooth_cap"], 64, 128, 256, 516})
            save_json(scaling, comparison(settings["widths"], caps, settings["pitch_ghz"],
                                          settings["span_thz"], settings["seed"],
                                          pump_workload=settings.get("pump_workload")))
        if not (directory / "result.json").exists():
            result = screen(proposal["experiment"], settings["widths"], settings["seed"],
                            settings["tooth_cap"], settings["pitch_ghz"], settings["span_thz"],
                            proposal.get("gain_budgets"), proposal.get("area_budgets"),
                            native_ports=proposal.get("native_ports"),
                            budgets_mm2=settings.get("area_budgets_mm2", DEFAULT_AREA_BUDGETS_MM2))
            if settings.get("compare_repeated_hankel"):
                from repeated_hankel_screen import planted_targets, serial_baseline
                baseline = serial_baseline(
                    settings["widths"], settings["seed"], settings["tooth_cap"],
                    settings["pitch_ghz"], settings["span_thz"])
                result["repeated_hankel_baseline"] = baseline
                for candidate_width, reference in zip(result["widths"], baseline["widths"]):
                    if candidate_width["status"] == "screened":
                        targets = planted_targets(reference["width"], settings["seed"])
                        reference["proposal_on_same_factor_generated_targets"] = compare_on_targets(
                            proposal["experiment"], *targets, native_port=ports[candidate_width["width"]])
                        if ports[candidate_width["width"]]["spatial_modes"] > 1:
                            reference["port_comparison"] = (
                                "Same logical matrices. The serial reference uses one spatial mode; "
                                "a physical port adapter and its cost have not been established."
                            )
            if not stored.exists():
                directory.mkdir(exist_ok=True)
                save_json(stored, proposal)
            save_json(directory / "result.json", result)
            print(f"{proposal['name']}: {result['status']}. Results in {directory / 'result.json'}")
            if result["status"] == "screened":
                outcome = "pass" if result["passes_field_spectrum_and_gain"] else "incomplete or failed"
                print(f"Field, spectrum and loaded native gain across the requested widths: {outcome}")
                combined = "pass" if result["passes_field_spectrum_gain_and_area"] else "incomplete or failed"
                print(f"Field, spectrum, loaded native gain and complete optical area at matched rates: {combined}")
        dispatch(run, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    start = commands.add_parser("start", help="Start a bounded same-session design search")
    start.add_argument("run", type=Path)
    start.add_argument("--thread", default=os.environ.get("CODEX_THREAD_ID"),
                       help="Codex thread UUID or exact name (default: current Codex thread)")
    start.add_argument("--remote", help="Optional app-server endpoint that hosts the target thread")
    start.add_argument("--remote-auth-token-env", help="Name of the environment variable for remote CLI authentication")
    start.add_argument("--rounds", type=int, default=2)
    start.add_argument("--widths", type=int, nargs="+", default=[8, 24, 48, 64, 128])
    start.add_argument("--tooth-cap", type=int, default=516)
    start.add_argument("--pitch-ghz", type=float, default=25.)
    start.add_argument("--span-thz", type=float, default=6.5)
    start.add_argument("--area-budgets-mm2", type=float, nargs="+", default=list(DEFAULT_AREA_BUDGETS_MM2),
                       help="Fixed packed areas for comparing whole-copy useful throughput")
    start.add_argument("--seed", type=int, default=271828)
    start.add_argument("--study", type=Path, help="Capped study directory containing verified.csv")
    start.add_argument("--prior-round", type=Path,
                       help="Completed round directory with proposal.json and result.json for follow-up")
    start.add_argument("--compare-repeated-hankel", action="store_true",
                       help="Evaluate the archived serial Hankel product alongside the proposal")
    add_workload_arguments(start)
    start.add_argument("--offline", action="store_true", help="Write requests locally without automatic queue delivery")
    submit = commands.add_parser("submit", help="Record a proposal and send its measured feedback to the next round")
    submit.add_argument("run", type=Path)
    submit.add_argument("--round", type=int, required=True)
    submit.add_argument("--proposal", type=Path, required=True)
    for name in ("notify", "status"):
        commands.add_parser(name).add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        execute(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
