"""Time-bounded evolutionary search over dense optical MVM design evaluators.

Each proposal is a complete architecture-specific design. Evaluation adapters
provide energy, installed parts and regenerated-field precision at the same
declared operating point. Retain separate fronts for different optical regimes.
"""
import argparse
import gzip
import importlib
import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from multiplier_area import estimate_trial_area, fixed_area_metrics


PROVIDERS = ("search_real_ring", "search_rows", "search_hankel", "search_archive")
SEARCH_SEED = 44603


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def open_result(path):
    """Read either a live JSON/JSONL or its losslessly compressed export."""
    path = Path(path)
    if not path.exists() and Path(str(path)+".gz").is_file():
        path = Path(str(path)+".gz")
    return gzip.open(path,"rt") if path.suffix==".gz" else path.open()


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON result: {type(value).__name__}")


def usable(result):
    return (result.get("universal") and result.get("feasible") and result.get("boundary") == "isolated"
            and result.get("precision_basis") == "propagation"
            and all(isinstance(result.get(key), (float, int)) and 0 < result[key] < math.inf
                    for key in ("energy_fj_mac", "rms", "guides", "rate_gvec_s")))


def native_width(row):
    # Legacy evaluators always completed a 128-wide MVM. Their config's
    # "width" can refer to a local tile, so it cannot supply the native width.
    r = row["result"]
    return row.get("dimension", r.get("native_width", r.get("dimension", 128)))


def trial_work(row):
    return native_width(row) ** 2


def trial_density(row):
    area = row.get("footprint") or estimate_trial_area(row["result"])
    allocation = area["area_mm2"] if area["area_complete"] else area["area_lower_bound_mm2"]
    return fixed_area_metrics(trial_work(row), row["result"]["rate_gvec_s"], allocation,
                              area_complete=area["area_complete"])


def objectives(row):
    result = row["result"]
    parts = result["parts"]
    receivers = parts.get("balanced_receivers", 0)
    holds = parts.get("hold_cells", parts.get("held_samples", 0))
    # Compare like resources separately. Tone addresses describe external
    # optical demand even when actual pump-programmer packaging is unknown.
    tones = result.get("pump_teeth", result.get("spectral_teeth", result.get("teeth", 0)))
    density = row.get("throughput_density") or trial_density(row)
    densities = [density["useful_tops_per_mm2"],
                 *(point["useful_tops_per_budget_mm2"] for point in density["fixed_area"])]
    widths = [native_width(row) if point["copies"] else 0 for point in density["fixed_area"]]
    return (result["energy_fj_mac"], result["rms"], result["guides"], receivers, holds,
            result["guides"]*tones, *(-d if d is not None else math.inf for d in densities),
            *(-width for width in widths))


def dominates(a, b):
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))


def front_key(row):
    r = row["result"]
    area = row.get("footprint") or estimate_trial_area(r)
    return row["provider"], r["architecture"], r["regime"], r["rate_gvec_s"], area["area_basis"], area["area_complete"]


def add_to_front(front, row):
    new = objectives(row)
    if any(dominates(objectives(x), new) or objectives(x) == new for x in front):
        return
    front[:] = [x for x in front if not dominates(new, objectives(x))]
    front.append(row)


def run(args):
    path = Path(args.output)
    path.mkdir(parents=True, exist_ok=True)
    log_path = path / "trials.jsonl"
    if log_path.exists() or (path / "status.json").exists():
        raise FileExistsError(f"Use a new output directory; trial history already exists at {log_path}")
    rng = np.random.default_rng(args.seed)
    started = time.monotonic()
    start_text = utc()
    modules, fronts, visited = {}, defaultdict(list), defaultdict(set)
    versions = {}
    counts, failures, work = Counter(), Counter(), Counter()
    last_snapshot = started
    last_discovery = -math.inf
    trial = 0
    def checkpoint(complete=False):
        save_json(path / "status.json", dict(started_utc=start_text, updated_utc=utc(),
                  wall_seconds=time.monotonic()-started, requested_seconds=args.seconds,
                  complete=complete, trials=trial, by_provider=counts, errors=failures,
                  evaluation_seconds=work, seed=args.seed, modules=list(modules)))
        save_json(path / "search-fronts.json", [row for f in fronts.values() for row in f])
    def discovery():
        # A normal rerun uses fixed on-disk models. Live development can enable
        # refreshing adapters and their small shared dependency set explicitly.
        dependencies = ("optimization_workload","multirow_energy","interleaved_ring","pump_reuse",
                        "search_rows","search_circulant","search_hankel","search_pair_bounds",
                        "search_reference_codes","search_native_dfg","search_widerange","search_selective")
        changed = set()
        for name in dict.fromkeys((*dependencies, *args.providers)):
            file = Path(__file__).with_name(name + ".py")
            if not file.is_file():
                continue
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            refresh = bool(versions.get(name)) and args.refresh and (
                versions[name] != digest or bool(changed))
            if name in versions and not refresh:
                continue
            module = importlib.import_module(name)
            if refresh:
                module = importlib.reload(module)
            if name in args.providers:
                if not (callable(getattr(module, "propose", None)) and callable(getattr(module, "evaluate", None))):
                    continue
                modules[name] = module
            versions[name] = digest
            changed.add(name)

    with log_path.open("x", buffering=1) as log:
        while time.monotonic()-started < args.seconds and (not args.trials or trial < args.trials):
            now = time.monotonic()
            if now-last_discovery > 10 or not modules:
                if args.stop_with and json.loads(Path(args.stop_with).read_text())["complete"]:
                    break
                discovery()
                last_discovery = now
            if not modules:
                raise RuntimeError("No evaluation adapters were found.")
            # Give slower propagation and newly available families comparable wall time.
            provider = min(modules, key=lambda k: (work[k], counts[k]))
            module = modules[provider]
            tick = time.monotonic()
            proposal = {}
            try:
                pools = [f for k, f in fronts.items() if k[0] == provider and f]
                for _ in range(12):
                    parent = None
                    if pools and rng.random() < .60:
                        pool = pools[rng.integers(len(pools))]
                        parent = pool[rng.integers(len(pool))]["config"]
                    if args.families:
                        proposal = module.propose(rng,parent,args.families)
                    else:
                        proposal = module.propose(rng, parent)
                    key = json.dumps(proposal, sort_keys=True, default=scalar)
                    if key not in visited[provider]:
                        break
                visited[provider].add(key)
                # All search points use the same validation seed. Final verification
                # uses different seeds and a larger independent matrix ensemble.
                result = module.evaluate(proposal, args.seed)
                row = json.loads(json.dumps(dict(trial=trial, provider=provider, config=proposal,
                                     seed=args.seed, result=result), allow_nan=False, default=scalar))
                row["footprint"] = estimate_trial_area(row["result"])
                if usable(row["result"]):
                    row["throughput_density"] = trial_density(row)
                    add_to_front(fronts[front_key(row)], row)
                counts[provider] += 1
            except Exception as error:
                row = dict(trial=trial, provider=provider, config=proposal, error=repr(error))
                failures[provider] += 1
            row["elapsed_seconds"] = round(time.monotonic()-started, 3)
            row["adapter_sha256"] = versions[provider]
            work[provider] += max(.025, time.monotonic()-tick)
            log.write(json.dumps(row, allow_nan=False, default=scalar, separators=(",",":"))+"\n")
            trial += 1
            if trial == 1 or time.monotonic()-last_snapshot > 30:
                checkpoint()
                last_snapshot = time.monotonic()
        checkpoint(complete=True)
    print((path / "status.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=3600.)
    parser.add_argument("--trials", type=int, default=0, help="optional trial cap, 0 means wall time only")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=SEARCH_SEED)
    parser.add_argument("--providers", nargs="+", choices=PROVIDERS, default=PROVIDERS)
    parser.add_argument("--families", nargs="+", help="restrict search_archive to these architecture families")
    parser.add_argument("--refresh", action="store_true", help="reload changed on-disk models during a development run")
    parser.add_argument("--stop-with", help="also stop when a companion status.json reports completion")
    args = parser.parse_args()
    if args.families:
        import search_archive
        if args.providers != ["search_archive"] or not set(args.families)<=set(search_archive.FAMILIES):
            parser.error("Use --providers search_archive with --families and supported family names.")
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.trials < 0:
        parser.error("Use positive duration and nonnegative trial cap.")
    run(args)


if __name__ == "__main__":
    main()
