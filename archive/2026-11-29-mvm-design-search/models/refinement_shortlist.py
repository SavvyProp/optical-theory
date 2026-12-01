"""Choose a manageable set of cross-family refinement finalists for a fresh audit."""
import argparse
from collections import Counter
import importlib
import json
from pathlib import Path

import numpy as np

from optimize_mvm import open_result, save_json
from refine_mvm import PANEL_SEED, comparison_group, family_of, quality, resources, revisions, signature
from refinement_stress import challenge, masked_readout, metrics, rows_readout
import search_hankel
import search_rows
from search_hankel import _input_signs, _row_signs


def key(row, name):
    return row["objectives"][name]


def robust(row):
    return max(key(row, k) for k in ("dense_rms", "in_range_structured_rms",
                                      "aligned_relative_rms", "null_absolute_rms"))


def select(rows):
    chosen = {}
    categories = []
    def pump_span(row):
        r = row["result"]
        return row["resources"].get("pump_span_thz",
            r.get("pump_span_thz", r.get("spectral_span_thz",
                  (r.get("pump_teeth",1)-1)*r.get("pump_pitch_ghz",50.)/1000)))
    width_limited = [r for r in rows if pump_span(r)<=6.5+1e-9]
    excluded_wide = len(rows)-len(width_limited)
    rows = width_limited
    def choose(label, pool, axes):
        if not pool:
            categories.append(dict(label=label, tested=0))
            return
        def scores(r):
            values = dict(r["objectives"], robust=robust(r),
                          more_macs_per_transit=-16384/r["result"]["visits"])
            return tuple(values[k] for k in axes)
        winner = min(pool, key=scores)
        uid = winner["trial"]
        chosen.setdefault(uid, dict(winner, selected_for=[]))["selected_for"].append(label)
        categories.append(dict(label=label, tested=len(pool), selected_trial=uid))
    for rate in (1., .5, .25):
        batch1 = [r for r in rows if r["comparison_group"]["vectors_per_weight_program"]==1
                  and r["comparison_group"]["rate_gvec_s"]==rate]
        for slope in sorted({r["comparison_group"]["useful_sfg_slope"] for r in batch1}):
            group = [r for r in batch1 if r["comparison_group"]["useful_sfg_slope"]==slope]
            if not group:
                continue
            start = f"fresh {rate:g} Gvec/s, {slope:g}× at each declared packet duration"
            near = [r for r in group if key(r,"dense_rms")<=.10]
            sub10 = [r for r in near if key(r,"energy_fj_mac")<10.]
            choose(start+", fewest guides at dense target", near,
                   ("nonlinear_guides","balanced_receivers","hold_cells","energy_fj_mac"))
            all_limits = [r for r in sub10 if robust(r)<=.1]
            in_range = [r for r in group if key(r,"dense_rms")<=.1
                        and key(r,"in_range_structured_rms")<=.1 and key(r,"null_absolute_rms")<=.1]
            choose(start+", minimum energy at dense target", near,
                   ("energy_fj_mac","in_range_structured_rms","nonlinear_guides"))
            choose(start+", fewest guides at energy and dense targets", sub10,
                   ("nonlinear_guides","balanced_receivers","hold_cells","energy_fj_mac"))
            choose(start+", smallest combined stress at energy and dense targets", sub10,
                   ("robust","energy_fj_mac","nonlinear_guides"))
            choose(start+", minimum energy passing all tested limits", all_limits,
                   ("energy_fj_mac","nonlinear_guides"))
            if rate==1.:
                choose(start+", smallest combined stress regardless of energy", group,
                       ("robust","energy_fj_mac"))
                choose(start+", minimum energy at dense and in-range structural limits", in_range,
                       ("energy_fj_mac","nonlinear_guides"))
                for resource in ("balanced_receivers", "hold_cells", "pump_field_coordinates",
                                 "more_macs_per_transit"):
                    label = (f"fewest {resource.replace('_',' ')}" if resource!="more_macs_per_transit"
                             else "most independent MACs per transit")
                    choose(start+", "+label+" at energy and dense targets", sub10,
                           (resource,"nonlinear_guides","energy_fj_mac"))
        hankel = [r for r in batch1 if r["provider"]=="search_hankel"]
        choose(f"full-output Hankel, fresh {rate:g} Gvec/s, minimum energy at dense target",
               [r for r in hankel if key(r,"dense_rms")<=.1],
               ("energy_fj_mac","in_range_structured_rms"))
        choose(f"full-output Hankel, fresh {rate:g} Gvec/s, best stress",
               hankel, ("robust","energy_fj_mac"))
    reused = [r for r in rows if r["comparison_group"]["vectors_per_weight_program"]>1]
    choose("repeated matrix only, minimum energy at dense target",
           [r for r in reused if key(r,"dense_rms")<=.1],
           ("energy_fj_mac","in_range_structured_rms"))
    comparable = {}
    for r in rows:
        if key(r,"dense_rms")>.1 or r["comparison_group"]["vectors_per_weight_program"]!=1:
            continue
        group = json.dumps(r["comparison_group"],sort_keys=True)
        family = family_of(r)
        label = "full-output" if family=="masked" else "row-output"
        block = comparable.setdefault(group,{})
        if label not in block or key(r,"energy_fj_mac")<key(block[label],"energy_fj_mac"):
            block[label] = r
    matched = []
    for group, block in comparable.items():
        if len(block)<2:
            continue
        point = dict(comparison_group=json.loads(group))
        for name,r in block.items():
            point[name] = dict(trial=r["trial"],architecture=r["result"]["architecture"],
                               **{k:key(r,k) for k in ("energy_fj_mac","dense_rms","in_range_structured_rms",
                                                       "nonlinear_guides","balanced_receivers")})
            if point["comparison_group"]["rate_gvec_s"]==1:
                chosen.setdefault(r["trial"],dict(r,selected_for=[]))["selected_for"].append(
                    f"matched complete systems at 1 Gvec/s, lowest-energy {name} at common dense limit")
        matched.append(point)
    return dict(criteria=categories, rows=list(chosen.values()), maximum_pump_span_thz=6.5,
                frontier_rows_outside_pump_span=excluded_wide, matched_full_and_row_output=matched)


def control_index(paths):
    counts = Counter()
    minima = {}
    for path in paths:
        try:
            source = open_result(path)
        except FileNotFoundError:
            continue
        with source:
            for line in source:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # The live log may end in a partial appended record.
                r = record.get("result", {})
                if not r or (r.get("boundary")=="isolated" and r.get("universal")):
                    continue
                key = r["architecture"], r["regime"], r["boundary"], r["precision_basis"]
                counts[key] += 1
                if r.get("feasible") and r.get("energy_fj_mac") and (
                        key not in minima or r["energy_fj_mac"]<minima[key]["result"]["energy_fj_mac"]):
                    minima[key] = dict(record, source_log=str(path))
    return [dict(architecture=k[0], regime=k[1], boundary=k[2], precision_basis=k[3],
                 trials=v, least_energy_feasible_screen=minima.get(k)) for k,v in counts.items()]


def coverage(path, versions):
    recorded, unique, active = Counter(), {}, {}
    with open_result(path) as log:
        for line in log:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            f = family_of(row)
            s = signature(row["provider"],row["config"])
            recorded[f] += 1
            unique.setdefault(f,set()).add(s)
            if row.get("model_revision")==versions.get(f) and row.get("stress"):
                active.setdefault(f,set()).add(s)
    return {f:dict(logged_evaluations=n, unique_programs=len(unique[f]),
                   full_panels_current_revision=len(active.get(f,set())))
            for f,n in recorded.items()}


def replay_matched(path, seed):
    """Score explicitly listed configurations under one loaded set of simulators."""
    versions = revisions()
    rows = []
    with open_result(path) as source:
        entries = json.load(source)
    for index, entry in enumerate(entries):
        p,c = entry["provider"],entry["config"]
        result = importlib.import_module(p).evaluate(c,seed)
        row = dict(entry, result=result, trial=index)
        row["resources"] = resources(row)
        row["comparison_group"] = comparison_group(row)
        row["stress"] = challenge(p,c,seed)
        # A dense orthogonal map can send a phase-code-matched input to
        # entirely in-range outputs. This isolates coherent input peaks
        # without repeated rows, a singular target or a clipped answer.
        if p in ("search_hankel","search_rows"):
            read = masked_readout(c,seed) if p=="search_hankel" else rows_readout(p,c,seed)
            q, triangular = np.linalg.qr(np.random.default_rng(seed+31805).normal(size=(128,128)))
            q *= np.sign(np.diag(triangular))
            codes = {str(k):np.random.default_rng(k).choice([-1.,1.],(2,128)) for k in (2596,1901,179891)}
            codes["golay"] = _input_signs("golay"),_row_signs("golay")
            orthogonal, nearby = {}, {}
            for name,(sx,sy) in codes.items():
                direction = q@sx-sy
                direction /= np.linalg.norm(direction)
                w = q-2*np.outer(direction,direction@q)
                x = np.tile(sx,(4,1))
                y = x@w.T
                np.testing.assert_allclose(w.T@w,np.eye(128),atol=1e-12)
                np.testing.assert_allclose(y,np.tile(sy,(4,1)),atol=1e-12)
                orthogonal[name] = metrics(read(w,x),y,w,"code_matched_orthogonal")
                if hasattr(read,"energy"):
                    orthogonal[name]["electrical_fj_mac"] = read.energy(w)
                pattern = np.ones(128)
                pattern[:59] = -1.
                w = sy[:,None]*(sx*pattern/np.sqrt(128))[None,:]+.05*q
                w /= np.linalg.norm(w,axis=1,keepdims=True)
                y = x@w.T
                assert np.linalg.matrix_rank(w)==128 and np.max(abs(y))<2.
                nearby[name] = metrics(read(w,x),y,w,"code_matched_near_rank_one")
                nearby[name]["condition_number"] = float(np.linalg.cond(w))
                if hasattr(read,"energy"):
                    nearby[name]["electrical_fj_mac"] = read.energy(w)
                if (p=="search_hankel" and name=="golay") or (p=="search_rows" and name=="2596"):
                    if p=="search_hankel":
                        schedule = search_hankel.mask_schedule(c)
                        norm = 2*schedule["strips"]*schedule["guard_ratio"]*np.mean(
                            1/(schedule["path_transmission"]*schedule["idler_suffix"]))
                        b = search_hankel.masked_sources(c,schedule,norm)
                        clock = int(np.random.default_rng(
                            np.random.SeedSequence(seed).spawn(3)[2]).integers(2**31))
                        coarse,fine = [search_hankel.masked_fields(
                            c,schedule,b,w,x[:1],f*c["width"],clock)[0] for f in (8,16)]
                    else:
                        _,tile,d,b,powers = search_rows.ledger(c)
                        run,_,_,_ = search_rows.factory(c,tile,d,b,powers,np.random.default_rng(seed),6)
                        coarse,fine = run(w,x[:1]),run(w,x[:1],True)
                    nearby[name]["unfitted_field_grid_change_over_target_rms"] = float(
                        np.linalg.norm(fine-coarse)/np.linalg.norm(y[:1]))
            row["dense_orthogonal_with_code_matched_input"] = orthogonal
            row["dense_full_rank_perturbation_near_rank_one"] = nearby
        row["objectives"] = quality(row)
        if "dense_orthogonal_with_code_matched_input" in row:
            groups = [row["dense_orthogonal_with_code_matched_input"],
                      row["dense_full_rank_perturbation_near_rank_one"]]
            row["expanded_panel_extrema"] = dict(
                energy_fj_mac=max([row["objectives"]["energy_fj_mac"]]+[
                    v.get("electrical_fj_mac",0) for group in groups for v in group.values()]),
                orthogonal_relative_rms_max=max(v["relative_rms"] for v in groups[0].values()),
                full_rank_near_rank_one_relative_rms_max=max(v["relative_rms"] for v in groups[1].values()))
        row["model_revision"] = versions[family_of(row)]
        rows.append(row)
    if len({json.dumps(r["comparison_group"],sort_keys=True) for r in rows})!=1:
        raise ValueError("Requested designs do not share a source, slope, duration and rate regime")
    return dict(panel_seed=seed,rows=rows,comparison_group=rows[0]["comparison_group"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("results/mvm-refinement"))
    parser.add_argument("--main-log", type=Path, default=Path("results/mvm-hour/trials.jsonl"))
    parser.add_argument("--additional-logs", type=Path, nargs="*", default=[],
                        help="Additional archive screening logs to index separately from finalists")
    parser.add_argument("--compare-configs", type=Path, help="Score an explicit JSON list of matched designs")
    parser.add_argument("--panel-seed", type=int, default=PANEL_SEED)
    args = parser.parse_args()
    if args.compare_configs:
        save_json(args.directory/"paired-tuning.json",replay_matched(args.compare_configs,args.panel_seed))
        raise SystemExit
    with open_result(args.directory/"fronts.json") as published:
        source = json.load(published)
    shortlist = select(source["rows"])
    shortlist["panel_seed"] = source["panel_seed"]
    shortlist["model_revisions"] = source.get("model_revisions", {})
    shortlist["coverage"] = coverage(args.directory/"trials.jsonl",shortlist["model_revisions"])
    try:
        with open_result(args.directory/"paired-tuning.json") as paired:
            snapshot = json.load(paired)
    except FileNotFoundError:
        snapshot = None
    if snapshot is not None:
        shortlist["explicit_matched_comparison"] = dict(
            file="paired-tuning.json", comparison_group=snapshot["comparison_group"],
            current=all(r.get("model_revision")==shortlist["model_revisions"].get(family_of(r))
                        for r in snapshot["rows"]),
            same_panel=snapshot["panel_seed"]==source["panel_seed"])
    shortlist["comparison_note"] = (
        "A nomination across packet durations or pump formats is conditional on that specific hardware; "
        "use comparison_group in the nominated row. Finalists require a new independent panel. "
        "The absolute null field uses unit RMS signal scale.")
    save_json(args.directory/"shortlist.json", shortlist)
    save_json(args.directory/"control-index.json", control_index([args.main_log,*args.additional_logs]))
