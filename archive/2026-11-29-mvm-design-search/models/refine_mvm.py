"""Stress-aware, cross-architecture refinement with normalized physical resources."""
import argparse
import ast
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np

from optimize_mvm import open_result, save_json, scalar, trial_density, trial_work, usable, utc
from multiplier_area import estimate_trial_area
import refinement_stress
import search_charge
import search_circulant
import search_hankel
import search_selective
import search_widerange


FAMILIES = ("rows", "wide", "real ring", "masked", "stored pump", "selective")
PROVIDERS = dict(zip(FAMILIES, ("search_rows", "search_archive", "search_real_ring",
                                "search_hankel", "search_archive", "search_archive")))
PART_AXES = ("nonlinear_guides", "balanced_receivers", "hold_cells", "pump_field_coordinates",
             "passive_split_or_combine_junctions", "routing_switches", "registered_optical_partials",
             "spectral_mask_phase_shifters", "external_iq_hybrids", "electronic_current_routers",
             "temporal_mode_ports")
DENSITY_AXES = ("negative_useful_tops_per_mm2", "negative_tops_in_50_mm2", "negative_tops_in_100_mm2")
AXES = ("energy_fj_mac", "dense_rms", "in_range_structured_rms", "aligned_relative_rms",
        "null_absolute_rms", *PART_AXES, *DENSITY_AXES)
PANEL_SEED = 735701
EXPLORATION_SEED = 931817
DEPENDENCIES = {
    "rows": ("search_rows",),
    "real ring": ("interleaved_ring", "search_real_ring"),
    "wide": ("search_rows", "search_widerange"),
    "masked": ("search_charge", "search_circulant", "search_hankel"),
    "stored pump": ("coded_multirow", "pump_reuse", "search_archive"),
    "selective": ("search_rows", "search_selective"),
}


def revisions():
    common = ("optimization_workload", "sfg_system", "multirow_energy")
    base = Path(__file__).resolve().parent
    names = set(common).union(*(set(v) for v in DEPENDENCIES.values()))
    hashes = {k: hashlib.sha256((base/(k+".py")).read_bytes()).digest() for k in names}
    source = (base/"search_archive.py").read_text()
    stored = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)
                  and n.name=="stored_pump")
    hashes["search_archive"] = hashlib.sha256(ast.get_source_segment(source,stored).encode()).digest()
    # Scope stress-factory updates to the circuits they affect. Shared panel
    # or metric changes still require fresh simulations of all families.
    source = (base/"refinement_stress.py").read_text()
    functions = {f.name:ast.get_source_segment(source, f).encode()
                 for f in ast.parse(source).body if isinstance(f, ast.FunctionDef)}
    stress_factories = dict(zip(FAMILIES, ("rows_readout", "rows_readout", "real_ring_readout",
                                           "masked_readout", "stored_readout", "selective_readout")))
    return {family:hashlib.sha256(b"".join(hashes[k] for k in (*common,*deps))+
            functions["metrics"]+functions["challenge"]+functions[stress_factories[family]]).hexdigest()[:16]
            for family,deps in DEPENDENCIES.items()}


def reload_solvers():
    # Reload in dependency order so modules importing functions by name see
    # the updated simulator. All imports happen between completed trials.
    for name in ("optimization_workload", "sfg_system", "multirow_energy", "coded_multirow",
                 "pump_reuse", "interleaved_ring", "search_real_ring", "search_rows",
                 "search_widerange", "search_charge", "search_circulant", "search_hankel", "search_selective",
                 "search_archive", "refinement_stress"):
        importlib.reload(importlib.import_module(name))


def family_of(row):
    p, c = row["provider"], row["config"]
    if p == "search_archive":
        return {"wide robust":"wide", "bounded launch":"rows", "selective SFG":"selective",
                "circular SFG":"masked", "charge SFG":"masked"}.get(c["design"], c["design"])
    if p == "search_hankel":
        return c["kind"]
    return {"search_rows":"rows", "search_real_ring":"real ring"}.get(p, p)


def resources(row):
    """Counts for the physically installed circuit. Control coordinates measure port capacity."""
    r, family = row["result"], family_of(row)
    c = row["config"].get("settings", row["config"])
    p = r["parts"]
    guides = int(r["guides"])
    teeth = int(r.get("pump_teeth") or r.get("spectral_teeth") or r["teeth"])
    iq = family in ("masked", "stored pump") or c.get("encoding") == "iq"
    def first(*names, default=0):
        return next((int(p[n]) for n in names if n in p), default)
    split = first("input_splitters", "data_splitters")+first("replica_data_splitters")
    pump_split = first("replica_pump_splitters")
    combine = first("partial_combiners", "output_accumulator_couplers")
    count = dict(nonlinear_guides=guides, pump_injection_sites=guides,
                 pump_field_coordinates=first("active_pump_controls", default=(2 if iq else 1)*guides*teeth),
                 addressed_pump_teeth=guides*teeth,
                 input_field_modulators=first("input_encoders", "input_modulators", default=128),
                 output_field_modulators=first("output_encoders", "output_modulators",
                                               "native_output_modulators", default=128),
                 input_output_demux_and_mux=4,
                 balanced_receivers=first("balanced_receivers")+first("balanced_phase_monitors"),
                 signal_balanced_receivers=first("balanced_receivers"),
                 balanced_phase_monitors=first("balanced_phase_monitors"),
                 hold_cells=first("hold_cells", "held_samples"),
                 external_iq_hybrids=first("external_iq_hybrids"),
                 pump_idler_separation_sites=guides,
                 selected_idler_sorter_sites=first("idler_selectors", "idler_sorters", default=guides),
                 passive_split_or_combine_junctions=split+pump_split+combine+first("quadrature_splitters")
                                                   +first("temporal_mode_mesh_couplers"),
                 data_split_junctions=split, pump_split_junctions=pump_split,
                 partial_sum_junctions=combine, electronic_sum_channels=first("analog_sum_channels"),
                 routing_switches=first("routing_switches", "data_switches")+first("feedback_switches")
                                  +first("idler_recirculation_switches")+first("time_demux_binary_switches"),
                 delay_or_return_paths=first("input_delay_paths")+first("return_delays", "return_loops"),
                 registered_optical_partials=first("registered_partial_paths"),
                 spectral_mask_phase_shifters=first("sign_shifters"),
                 mask_wavelength_routers=first("mask_wavelength_routers"),
                 output_phase_settings_per_vector=first("output_phase_settings"),
                 common_output_quadrature_settings=first("common_output_quadrature_settings"),
                 paired_readout_channels=first("paired_band_readouts"),
                 paired_spectral_ports=first("paired_wdm_ports"),
                 local_homodyne_demux_banks=first("matched_receiver_demux_banks") if c.get("charge") else 0,
                 electronic_current_routers=first("electronic_current_routers"),
                 partial_charge_samples_per_vector=first("partial_samples_per_vector"),
                 local_lo_delay_selections=first("local_lo_delay_selections"),
                 pilot_tone_sources=first("pilot_tone_sources"),
                 idler_phase_servos=first("idler_phase_servos"), idler_delay_servos=first("idler_delay_servos"),
                 quadrature_splitters=first("quadrature_splitters"),
                 fixed_output_equalizers=first("fixed_output_equalizers"),
                 temporal_mode_mesh_couplers=first("temporal_mode_mesh_couplers"),
                 temporal_mode_ports=first("temporal_mode_ports"),
                 extra_analog_hold_selectors=first("extra_hold_selectors"),
                 fixed_partial_deskew_delays=first("fixed_partial_deskew_delays"))
    if family == "masked":
        # The shared selected idler band is sorted once at the final 128-channel receiver.
        # Optical phase-registration resources for pre-combination are reported separately.
        count["selected_idler_sorter_sites"] = first("matched_receiver_demux_banks", default=1)
        count["delay_or_return_paths"] = first("data_switches")+first("incremental_idler_delays")
    count["readout_hybrids"] = count["balanced_receivers"]
    count["receiver_photodiodes"] = 2*count["balanced_receivers"]
    count["signal_photodiodes"] = 2*count["signal_balanced_receivers"]
    count["monitor_photodiodes"] = 2*count["balanced_phase_monitors"]
    count["pump_span_thz"] = float(r.get("spectral_span_thz", r.get("pump_span_thz",
                                   (teeth-1)*r.get("pump_pitch_ghz",50.)/1000)))
    work = trial_work(row)
    count["macs_per_guide_transit"] = work/r["visits"]
    count["useful_tmac_per_second_per_guide"] = work*r["rate_gvec_s"]/(1000*guides)
    return count


def comparison_group(row):
    r, family = row["result"], family_of(row)
    c = row["config"].get("settings", row["config"])
    pump = "native complex" if family == "masked" or c.get("encoding") == "iq" else "signed real"
    if family == "stored pump":
        pump = "separate signed rows with external hybrid"
    pulse = 20 if family == "masked" else r["packet_ps"]
    area = row.get("footprint") or estimate_trial_area(r)
    return dict(rate_gvec_s=r["rate_gvec_s"], useful_sfg_slope=c["slope"], pulse_ps=pulse,
                area_basis=area["area_basis"],area_complete=area["area_complete"],
                has_priced_devices=area["area_mm2"] is not None or area["area_lower_bound_mm2"] is not None,
                optical_weight_format=pump, vectors_per_weight_program=int(c.get("batch", 1)),
                input_headroom_policy=("bounded isolated source" if r.get("input_headroom",10**6)<
                                      r.get("signed_headroom",r.get("clip",0)) else "matched output range"),
                guide_peak_fraction=c.get("peak_fraction",1.))


def quality(row):
    r, panel = row["result"], row["stress"]
    in_range = [v.get("worst_probe_relative_rms", v["in_range_relative_rms"]) for k, v in panel.items()
                if k not in ("aligned_and_cancelling", "common_dense")]
    a = panel["aligned_and_cancelling"]
    # The aligned probe has 127 nonzero coordinates and one zero row.
    aligned_rms = math.sqrt(127.)
    energy = max([float(r["energy_fj_mac"])]+[v.get("electrical_fj_mac", 0) for v in panel.values()])
    area = row.get("footprint") or estimate_trial_area(r)
    density = row.get("throughput_density") or trial_density(row)
    capacities = {point["budget_mm2"]: point["useful_tops"] for point in density["fixed_area"]}
    return dict(energy_fj_mac=energy, dense_rms=panel["common_dense"]["relative_rms"],
                known_device_area_lower_bound_mm2=area["area_lower_bound_mm2"] or 0.,
                negative_useful_tops_per_mm2=-(density["useful_tops_per_mm2"] or 0.),
                negative_tops_in_50_mm2=-(capacities[50.] or 0.),
                negative_tops_in_100_mm2=-(capacities[100.] or 0.),
                in_range_structured_rms=max(in_range),
                aligned_relative_rms=a["aligned_absolute_rms"]/aligned_rms,
                null_absolute_rms=a["null_absolute_rms"],
                **{k:row["resources"][k] for k in PART_AXES})


def signature(provider, config):
    return (provider, json.dumps(config, sort_keys=True, default=scalar))


def add_front(fronts, row):
    key = json.dumps(row["comparison_group"], sort_keys=True)
    front = fronts[key]
    new = np.array([row["objectives"][k] for k in AXES])
    if front:
        vals = np.array([[item["objectives"][k] for k in AXES] for item in front])
        if np.any((vals<=new).all(axis=1)):
            return
        keep = ~(new<=vals).all(axis=1)
        front[:] = [item for item, retained in zip(front, keep) if retained]
    front.append(row)


def recommend(pool, rng):
    """Vary resource and stress priorities to improve different parts of the frontier."""
    sample = [pool[i] for i in rng.choice(len(pool), size=min(24, len(pool)), replace=False)]
    values = np.array([[r["objectives"][k] for k in AXES] for r in sample])
    for ix,r in enumerate(sample):
        if not r["comparison_group"]["has_priced_devices"]:
            values[ix,-len(DENSITY_AXES):]=np.inf
    # Use comparable relative ranks without treating part types as interchangeable.
    ranks = np.sum(values[None, :, :]<values[:, None, :], axis=1)/max(1, len(sample)-1)
    weights = rng.dirichlet(np.full(len(AXES), .35))
    if rng.random()<.65:
        ranks += (values[:, :1]>10)*.5 + (values[:, 1:2]>.10)*.5
    return sample[int(np.argmin(ranks@weights))]["config"]


def propose(family, rng, parent):
    module = importlib.import_module(PROVIDERS[family])
    if family == "wide":
        p = parent["settings"] if parent else None
        if (p and "replicas" in p) or rng.random()<.65:
            p = dict(p, replicas=p.get("replicas",1)) if p else None
            return {"design":"wide", "settings":search_widerange.propose_robust(rng, p)}
        return {"design":"wide", "settings":search_widerange.propose(rng, p)}
    if family == "selective":
        setting = parent["settings"] if parent else None
        single = (setting.get("projection")=="single" if setting else rng.random()<.4)
        return {"design":"selective SFG", "settings":search_selective.propose(rng,setting,single=single)}
    if family == "stored pump":
        for _ in range(64):
            candidate = module.propose(rng, parent)
            if candidate["design"] == "stored pump":
                return candidate
    if family == "masked":
        if (parent and parent.get("charge")) or rng.random()<.18:
            return search_charge.propose(rng, parent)
        if (parent and parent.get("cyclic")) or rng.random()<.18:
            return search_circulant.propose(rng, parent)
        for _ in range(64):
            candidate = search_hankel.propose(rng, parent)
            if candidate["kind"]=="masked":
                if parent is None or rng.random()<.18:
                    candidate["cyclic"] = bool(rng.random()<.40)
                if candidate.get("cyclic"):
                    candidate["compiler"] = "fourier"
                if rng.random()<.10:
                    candidate["clip"] = float(rng.choice((3., 4.5, math.sqrt(384.))))
                return candidate
    if family in ("rows", "real ring"):
        return module.propose(rng, parent)
    raise RuntimeError(f"Could not draw {family}")


def starting_pool(paths):
    pools = defaultdict(list)
    for path in paths:
        try:
            with open_result(path) as source:
                rows = json.load(source)
        except (FileNotFoundError, json.JSONDecodeError):
            continue
        for row in rows:
            if usable(row["result"]):
                family, p, c = family_of(row), row["provider"], row["config"]
                if p=="search_archive" and family in ("rows","masked"):
                    row = dict(row, provider=PROVIDERS[family], config=c["settings"])
                if p=="search_archive" and family=="wide":
                    row = dict(row, config=dict(design="wide",settings=c["settings"]))
                pools[family].append(row)
    return pools


def restore_log_for_append(path):
    """A resumed live history must include its archived prefix before appending."""
    if path.exists() or not Path(str(path)+".gz").exists():
        return
    temporary = path.with_suffix(path.suffix+".resume.tmp")
    with open_result(path) as archive, temporary.open("w") as restored:
        shutil.copyfileobj(archive,restored)
    temporary.replace(path)


def seed_config(pool, rng):
    sample = [pool[i] for i in rng.choice(len(pool), size=min(16, len(pool)), replace=False)]
    key = ("energy_fj_mac", "rms", "guides")[int(rng.integers(3))]
    return min(sample, key=lambda r:r["result"][key])["config"]


def run(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    log_path = out/"trials.jsonl"
    rng = np.random.default_rng(args.seed)
    fronts, seen, cost, counts, failures = defaultdict(list), set(), Counter(), Counter(), Counter()
    started, start_text = time.monotonic(), utc()
    revision = revisions()
    past = defaultdict(dict)
    paths = [args.main_fronts, *args.additional_fronts]
    main = starting_pool(paths)
    warm = defaultdict(list)
    if args.replay:
        with open_result(args.replay) as old:
            for line in old:
                row = json.loads(line)
                family = family_of(row)
                if family in FAMILIES:
                    warm[family].append(row["config"])
    if args.resume:
        with open_result(out/"status.json") as previous:
            old_status = json.load(previous)
        restore_log_for_append(log_path)
        restore_log_for_append(out/"errors.jsonl")
        if old_status["tuning_panel_seed"]!=args.panel_seed:
            raise ValueError("Resume requires the same tuning panel")
        start_text = old_status["started_utc"]
        started -= (datetime.now(timezone.utc)-datetime.fromisoformat(start_text)).total_seconds()
        with open_result(log_path) as history:
            for line in history:
                row = json.loads(line)
                family = family_of(row)
                config, provider = row["config"], row["provider"]
                sig = signature(provider, config)
                counts[family] += 1
                past[family][sig] = config
                if row.get("model_revision")==revision[family]:
                    seen.add((revision[family],sig))
                    if row.get("objectives"):
                        row["resources"] = resources(row)
                        row["comparison_group"] = comparison_group(row)
                        row["objectives"] = quality(row)
                        add_front(fronts, row)
        for family in past:
            warm[family].extend(c for s,c in past[family].items() if (revision[family],s) not in seen)
        if (out/"errors.jsonl").exists():
            with open_result(out/"errors.jsonl") as errors:
                for line in errors:
                    family = json.loads(line)["family"]
                    failures[family] += 1
                    counts[family] += 1
    failures_file = out/"errors.jsonl"
    def checkpoint(done):
        flat = [r for f in fronts.values() for r in f]
        save_json(out/"fronts.json", dict(axes=AXES, panel_seed=args.panel_seed, rows=flat,
                                         model_revisions=revision))
        save_json(out/"status.json", dict(complete=done, started_utc=start_text, updated_utc=utc(),
                  wall_seconds=time.monotonic()-started, requested_seconds=args.seconds,
                  trials=sum(counts.values()), by_family=counts, errors=failures, front_rows=len(flat),
                  groups=len(fronts), tuning_panel_seed=args.panel_seed, proposal_seed=args.seed,
                  active_model_revisions=revision, queued_rechecks={k:len(v) for k,v in warm.items()}))
    tick = time.monotonic()
    mode = "a" if args.resume else "x"
    with log_path.open(mode, buffering=1) as log, failures_file.open(mode, buffering=1) as err:
        while time.monotonic()-started < args.seconds and (not args.trials or sum(counts.values())<args.trials):
            family = min(FAMILIES, key=lambda k:(cost[k], counts[k]))
            provider = PROVIDERS[family]
            now = time.monotonic()
            pool = [r for f in fronts.values() for r in f if family_of(r)==family]
            config = {}
            try:
                for _ in range(64):
                    source, parent = "draw", None
                    if warm[family] and (not pool or rng.random()<.50):
                        config = warm[family].pop(0)
                        source = "replayed prior proposal"
                        sig = signature(provider, config)
                        if (revision[family],sig) not in seen:
                            break
                        continue
                    if pool and rng.random()<.72:
                        source, parent = "stress and parts", recommend(pool, rng)
                    elif main.get(family) and rng.random()<.8:
                        source, parent = "main search", seed_config(main[family], rng)
                    config = (dict(parent) if parent and rng.random()<.13
                              else propose(family, rng, parent))
                    sig = signature(provider, config)
                    if (revision[family],sig) not in seen:
                        break
                if (revision[family],sig) in seen:
                    raise ValueError("Repeated draws exhausted")
                seen.add((revision[family],sig))
                past[family][sig] = config
                if family=="stored pump":
                    result = importlib.import_module(provider).stored_pump(config["settings"], args.panel_seed)
                elif family=="wide":
                    result = search_widerange.evaluate(config["settings"], args.panel_seed)
                else:
                    result = importlib.import_module(provider).evaluate(config, args.panel_seed)
                row = dict(trial=sum(counts.values()), provider=provider, config=config, result=result,
                           source=source, tuning_panel_seed=args.panel_seed,
                           model_revision=revision[family], elapsed_seconds=round(now-started, 3))
                row["footprint"]=estimate_trial_area(result)
                if usable(result):
                    row["throughput_density"] = trial_density(row)
                    row["resources"] = resources(row)
                    row["comparison_group"] = comparison_group(row)
                    row["stress"] = refinement_stress.challenge(provider, config, args.panel_seed)
                    row["objectives"] = quality(row)
                    if not all(math.isfinite(v) for v in row["objectives"].values()):
                        raise ValueError("A comparison objective is not finite")
                    add_front(fronts, row)
                log.write(json.dumps(row, default=scalar, allow_nan=False, separators=(",", ":"))+"\n")
            except Exception as e:
                failures[family] += 1
                err.write(json.dumps(dict(family=family, provider=provider, config=config, error=repr(e)),
                                     default=scalar)+"\n")
            counts[family] += 1
            cost[family] += max(.025, time.monotonic()-now)
            if sum(counts.values())==1 or time.monotonic()-tick>25:
                new_revision = revisions()
                updated = {k for k in revision if new_revision[k]!=revision[k]}
                if updated:
                    reload_solvers()
                    for k in updated:
                        warm[k] = list(past[k].values())
                    for key in list(fronts):
                        fronts[key] = [r for r in fronts[key] if family_of(r) not in updated]
                        if not fronts[key]:
                            del fronts[key]
                    revision = new_revision
                checkpoint(False)
                main = starting_pool(paths)
                tick = time.monotonic()
        checkpoint(True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--main-fronts", type=Path, default=Path("results/mvm-hour/search-fronts.json"))
    p.add_argument("--additional-fronts", type=Path, nargs="*", default=[],
                   help="Optional complete-system parent proposals from other architecture searches")
    p.add_argument("--replay", type=Path, help="Re-evaluate prior configurations under the current evaluator")
    p.add_argument("--resume", action="store_true", help="Resume and re-evaluate any outdated models")
    p.add_argument("--seconds", type=float, default=2600.)
    p.add_argument("--trials", type=int, default=0)
    p.add_argument("--seed", type=int, default=EXPLORATION_SEED)
    p.add_argument("--panel-seed", type=int, default=PANEL_SEED)
    args = p.parse_args()
    if args.seconds<=0 or args.trials<0:
        p.error("Use a positive duration and nonnegative trial limit.")
    run(args)
