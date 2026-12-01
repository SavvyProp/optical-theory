"""Select tooth-capped MVM finalists on tuning results and audit independent panels."""
import argparse
import csv
import hashlib
import importlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import isfinite
from pathlib import Path


from optimize_mvm import open_result, save_json, scalar
from multiplier_area import DEFAULT_AREA_BUDGETS_MM2, estimate_trial_area, fixed_area_metrics, matrix_capacity_by_budget


CAPS = (128, 256, 516)
SEEDS = (7819063, 8952071)


def key(row):
    program = [row["dimension"], row["provider"], row["config"]]
    return row.get("id") or hashlib.sha256(json.dumps(program, sort_keys=True).encode()).hexdigest()[:16]


def records(path):
    if path.exists() or path.with_suffix(path.suffix+".gz").exists():
        with open_result(path) as stream:
            for line in stream:
                if line.endswith("\n"):
                    yield json.loads(line)


def valid_caps(row, caps=None):
    caps = tuple(caps or row.get("search_caps",CAPS))
    s = row["spectrum"]
    used = max(s["pump_teeth"], s["source_teeth"])
    limit = {"6.5 THz":6.5, "12.8 THz":12.8}[row["band_class"]]
    if (s["source_span_thz"] > limit + 1e-10 or s["pump_span_thz"] > limit + 1e-10
            or s["data_pitch_ghz"] != {128: 50., 256: 25.}[row["dimension"]]):
        return []
    if s["pump_pitch_ghz"] < 12.5-1e-9 or s["source_teeth"] < s["pump_teeth"]:
        return []
    return [cap for cap in caps if cap >= used]


def family(row):
    p, c = row["provider"], row["config"]
    if p == "search_archive":
        return c["design"]
    if p == "search_rows":
        return "row " + c["encoding"]
    if p == "capacity_hankel":
        return ("Hankel " + c["kind"]) + (" local-charge" if c.get("charge") else " optical")
    if p == "search_hankel":
        return ("circular" if c.get("cyclic") else "Hankel") + (" local-charge" if c.get("charge") else " optical")
    if p == "capacity_stripes":
        return "column-stripe row"
    if c.get("cyclic") or c.get("family") == "circular":
        return "circular"
    return row.get("family", c.get("family", p))


def search_caps(root):
    status = root/"status.json"
    return tuple(sorted(set(json.loads(status.read_text()).get("caps",CAPS)))) if status.exists() else CAPS


def shortlist(root, additional_roots=()):
    caps = search_caps(root)
    requested = root/"extra-programs.json"
    controls = set(json.loads(requested.read_text())) if requested.exists() else set()
    best = {}

    def select(category, score, row):
        if category not in best or score < best[category][0]:
            best[category] = score, row

    paths = {p.parent/"trials.jsonl" for segment in (root, *additional_roots)
             for p in segment.glob("*/trials.jsonl*") if p.name in ("trials.jsonl","trials.jsonl.gz")}
    for path in sorted(paths):
        for row in records(path):
            r = row.get("result", {})
            if not r or "spectrum" not in row or "caps" not in row:
                continue
            c = row["config"].get("settings", row["config"])
            e, err = r.get("energy_fj_mac"), r.get("rms")
            if not isinstance(e, (float, int)) or not isinstance(err, (float, int)):
                continue
            rate = r.get("rate_gvec_s", c.get("rate"))
            if not isfinite(e) or not isfinite(err) or rate not in (.25,1.):
                continue
            if r.get("precision_basis", "propagation") != "propagation" or not r.get("feasible") or not r.get("universal"):
                continue
            slope = c.get("slope", r.get("slope"))
            if slope not in (1, 4):
                continue
            clip = r.get("signed_headroom", c.get("clip", 3.))
            head = c.get("input_headroom", r.get("input_headroom", clip))
            supply = "bounded" if head < 2.99 else "equal"
            area = row.get("footprint") or {}
            value = area.get("area_mm2") if area.get("area_complete") else area.get("area_lower_bound_mm2")
            for cap in valid_caps(row,caps):
                base = (row["dimension"], cap, slope, supply, row["band_class"])
                if value is not None and err <= .10:
                    for budget in DEFAULT_AREA_BUDGETS_MM2:
                        if value <= budget:
                            select(("across widths", *base[1:], "largest native matrix", budget, rate, area["area_basis"]),
                                   (-row["dimension"], value, e), row)
                if value is not None and cap==max(caps) and err<=.10 and row["band_class"]=="6.5 THz":
                    # Keep lower-bound density estimates in their own evidence class.
                    metrics = fixed_area_metrics(row["dimension"]**2, rate, value, area_complete=area["area_complete"])
                    select((*base,"density by family",family(row),area["area_basis"]),
                           (-metrics["useful_tops_per_mm2"],e,err),row)
                    for capacity in metrics["fixed_area"]:
                        if capacity["copies"]:
                            select((*base,"packed useful TOPS",capacity["budget_mm2"],area["area_basis"]),
                                   (-capacity["useful_tops"],e,err),row)
                if row.get("id") in controls:
                    select((*base,"explicit reference",row["id"]), (e,err),row)
                if rate == .25:
                    if cap == max(caps) and row["band_class"] == "6.5 THz" and slope == 4 and err <= .10:
                        select((row["dimension"],cap,slope,"any launch","6.5 THz","0.25G fewest guides"),
                               (r["guides"],e,err), row)
                    continue
                # Preserve a result even when every candidate misses the precision target.
                select((*base, "precision"), (err, e), row)
                if err <= .10:
                    select((*base, "energy"), (e, err), row)
                    select((*base, "guides at precision target"), (r["guides"], e, err), row)
                    if c.get("hop_db",.2) >= .5 and cap==max(caps):
                        select((*base, "higher section loss"),(e,err),row)
                if err <= .096:
                    select((*base, "precision margin"), (e, err), row)
                if e < 10 and err <= .10:
                    select((*base, "guides"), (r["guides"], e, err), row)
                stress = r.get("inrange_crest_worst_code_regenerated_rms",r.get("inrange_crest_regenerated_rms"))
                if stress is not None and stress <= .1 and err <= .1:
                    select((*base, "in-range accuracy"),(e,stress),row)
                if cap == max(caps) or (cap==min(caps) and row["provider"] in ("capacity_stripes","search_hankel","capacity_hankel")):
                    # Also include a family's lowest-error point when it misses the target.
                    rank = (0,e,err) if err <= .10 else (1,err,e)
                    select((*base, "family", family(row)), rank, row)
    picks = {}
    for category, (_, row) in best.items():
        uid = key(row)
        if uid not in picks:
            picks[uid] = {k: row[k] for k in ("dimension", "provider", "config", "spectrum", "caps", "band_class")}
            picks[uid].update(id=uid, search_caps=list(caps), family=family(row), categories=[], screen={
                k:row["result"].get(k) for k in ("energy_fj_mac","rms","guides","visits")})
        picks[uid]["categories"].append(category)
    def priority(row):
        return (not any(c[5] in ("density by family","packed useful TOPS","largest native matrix") for c in row["categories"]),
                not any(c[5] == "energy" for c in row["categories"]),
                not any(c[5] == "family" for c in row["categories"]), row["screen"]["energy_fj_mac"])
    return sorted(picks.values(), key=priority)


def audit(job):
    row, seed = job
    c, p, n = row["config"], row["provider"], row["dimension"]
    mod = importlib.import_module(p)
    out = dict(id=row["id"], seed=seed, dimension=n, provider=p)
    try:
        r = mod.validate(c,seed)
        assert valid_caps(row) == row["caps"], "Spectrum or cap inconsistency"
        assert r["feasible"] and r["universal"] and r["rms"] >= 0 and isfinite(r["energy_fj_mac"])
        local = r.get("pump_teeth", r.get("spectral_teeth", r.get("teeth")))
        if local is not None:
            assert local == row["spectrum"]["pump_teeth"], "Pump occupancy changed in validation"
        if "pump_source_union_teeth" in r:
            assert r["pump_source_union_teeth"] == row["spectrum"]["source_teeth"], "Source union mismatch"
        assert r["visits"] * 2 * row["spectrum"]["pump_teeth"] >= n**2, "Insufficient independent settings"
        if r.get("raw_idler_bins") is not None:
            assert r["raw_idler_bins"] == row["spectrum"]["raw_idler_bins"], "Raw idler mismatch"
        if p == "search_rows":
            stress = mod.challenge(c,seed)
        elif n == 128 and p in ("search_hankel", "search_archive","search_real_ring"):
            from refinement_stress import challenge
            stress = challenge(p,c,seed)
        elif r.get("structured"):
            stress = r["structured"]
        else:
            stress = mod.challenge(c,seed)
        out.update(result=r, stress=stress)
    except (ArithmeticError, ValueError, AssertionError) as err:
        out["rejection"] = repr(err)
    return out


def update(root, workers, limit):
    picks = shortlist(root)
    save_json(root/"finalists.json", picks)
    catalog_path = root/"audited-programs.json"
    catalog = {p["id"]:p for p in json.loads(catalog_path.read_text())} if catalog_path.exists() else {}
    catalog.update((p["id"],p) for p in picks[:limit or None])
    save_json(catalog_path,list(catalog.values()))
    path = root/"audit.jsonl"
    done = {(r["id"],r["seed"]) for r in records(path)}
    jobs = [(r,s) for r in picks[:limit or None] for s in SEEDS if (r["id"],s) not in done]
    with path.open("a",buffering=1) as out, ProcessPoolExecutor(max_workers=workers) as pool:
        # A large matrix can take much longer than the other independent
        # panels. Publish each completed result immediately for live audits.
        futures = [pool.submit(audit, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            out.write(json.dumps(result,default=scalar,allow_nan=False,separators=(",",":"))+"\n")
    return summarize(root, list(catalog.values()), picks)


def summarize(root, picks, nominated=None):
    panels = {(a["id"],a["seed"]):a for a in records(root/"audit.jsonl")}
    for extra in records(root/"extended-hankel.jsonl"):
        k = extra["id"], extra["seed"]
        if k in panels and "result" in extra:
            panels[k] = dict(panels[k], result=extra["result"])
    rows = []
    for pick in picks:
        both = [panels.get((pick["id"],s)) for s in SEEDS]
        if any(a is None or "rejection" in a for a in both):
            continue
        r = both[0]["result"]
        parts = r.get("parts", {})
        c = pick["config"].get("settings",pick["config"])
        cases = [a["stress"].get("in_range_code_2596",{}) for a in both]
        crest = [s.get("relative_rms",s.get("rms")) for s in cases]
        selected_idlers = pick["spectrum"].get("selected_idler_bins")
        if selected_idlers is None and pick["provider"] == "capacity_hankel":
            selected_idlers = c["width"] if c["kind"]=="ordinary" else pick["spectrum"]["raw_idler_bins"]
        level = [p["result"]["energy_fj_mac"] for p in both]
        err = [p["result"]["rms"] for p in both]
        rec = dict(id=pick["id"],current_finalist=pick["id"] in {p["id"] for p in (nominated or picks)},
                   native_io_caps=",".join(str(cap) for cap in pick["caps"] if cap>=pick["dimension"]),
                   native_io_and_collected_idler_caps=",".join(str(cap) for cap in pick["caps"] if
                        selected_idlers is not None and cap>=max(pick["dimension"],selected_idlers)),
                   rate_gvec_s=r["rate_gvec_s"],family=family(pick), dimension=pick["dimension"], band_class=pick["band_class"], caps=",".join(map(str,pick["caps"])),
                   slope=c.get("slope",r.get("slope")), input_headroom=c.get("input_headroom",r.get("input_headroom",c.get("clip",3))),
                   energy_fj_mac=max(level),rms_A=err[0],rms_B=err[1],worst_dense_rms=max(err),
                   in_range_code_2596_worst_rms=max(crest) if all(x is not None for x in crest) else None,
                   guides=r["guides"],visits=r["visits"],macs_per_visit=pick["dimension"]**2/r["visits"],
                   installed_guide_frequency_slots=r["guides"]*pick["spectrum"]["pump_teeth"],
                   pump_injection_ports=parts.get("pump_injection_ports",r["guides"]),
                   encoding=c.get("encoding","complex"),projection=c.get("projection"),
                   section_loss_db=c.get("hop_db",.2),
                   balanced_receivers=parts.get("balanced_receivers"),phase_monitors=parts.get("balanced_phase_monitors",0),
                   hold_cells=parts.get("hold_cells",parts.get("held_samples")),
                   raw_idler_bins=pick["spectrum"].get("raw_idler_bins"),
                   raw_idler_span_thz=pick["spectrum"].get("raw_idler_span_thz"),
                   raw_idler_union_bins=r.get("raw_idler_union_teeth"),
                   raw_idler_union_span_thz=r.get("raw_idler_union_span_thz"),
                   selected_idler_bins=selected_idlers,selected_idler_union_teeth=r.get("selected_idler_union_teeth"),
                   output_teeth=pick["dimension"],
                   pump_teeth=pick["spectrum"]["pump_teeth"],source_teeth=pick["spectrum"]["source_teeth"],
                   data_pitch_ghz=pick["spectrum"]["data_pitch_ghz"],pump_pitch_ghz=pick["spectrum"]["pump_pitch_ghz"],
                   source_span_thz=pick["spectrum"]["source_span_thz"],dense_matrices_per_panel=r.get("matrix_count"))
        rec.update(estimate_trial_area(r))
        metrics = fixed_area_metrics(pick["dimension"]**2, r["rate_gvec_s"], rec["area_lower_bound_mm2"], area_complete=False)
        rec["useful_tops"] = metrics["useful_tops"]
        rec["useful_tops_per_mm2_upper_bound"] = metrics["useful_tops_per_mm2"]
        for capacity in metrics["fixed_area"]:
            rec[f'packed_useful_tops_upper_bound_{capacity["budget_mm2"]:g}_mm2'] = capacity["useful_tops"]
        rows.append(rec)
    if rows:
        with (root/"verified.csv").open("w",newline="") as out:
            writer=csv.DictWriter(out,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    status = {"independent_seeds":list(SEEDS), "selected":len(nominated or picks), "audited_or_queued":len(picks), "verified":len(rows),
              "panel_rejections":[{"id":a["id"],"seed":a["seed"],"reason":a["rejection"]}
                                  for a in panels.values() if "rejection" in a],
              "selection_policy":"Fresh 1 Gvector/s, 1x or 4x conversion; bounded and equal launch ranges kept separate; 10% field RMS."}
    groups = []
    capacity_groups = {}
    for n in (128,256):
        for cap in search_caps(root):
            for band in ("6.5 THz","12.8 THz"):
                for slope in (1,4):
                    for supply in ("bounded","equal"):
                        same_resource=[r for r in rows if r["rate_gvec_s"]==1. and r["dimension"]==n and cap in map(int,r["caps"].split(","))
                                       and r["slope"]==slope and ("bounded" if r["input_headroom"]<2.99 else "equal")==supply]
                        compared=[r for r in same_resource if r["band_class"]==band]
                        span_limit=float(band.split()[0])
                        inside=[r for r in same_resource if r["source_span_thz"]<=span_limit+1e-9 and r["worst_dense_rms"]<=.1]
                        inclusive=min(inside,key=lambda r:(r["energy_fj_mac"],r["guides"]),default=None)
                        qualified=[r for r in compared if r["worst_dense_rms"]<=.1]
                        capacity_groups.setdefault((cap,band,slope,supply),[]).extend(qualified)
                        choose = min(qualified,key=lambda r:(r["energy_fj_mac"],r["guides"]),default=None)
                        all_probes=[r for r in qualified if r["in_range_code_2596_worst_rms"] is not None
                                    and r["in_range_code_2596_worst_rms"]<=.1]
                        groups.append(dict(dimension=n,cap=cap,band_class=band,slope=slope,launch=supply,
                                           audited=len(compared),passes_dense=len(qualified),
                                           passes_dense_and_code=len(all_probes),
                                           best_energy=choose["id"] if choose else None,
                                           best_energy_inclusive_bandwidth= inclusive["id"] if inclusive else None))
    status["groups"]=groups
    status["largest_native_matrix_by_area"] = [
        dict(pump_cap=cap, band_class=band, slope=slope, launch=supply,
             evidence="Two independent single-stage panels at 1 Gvector/s and at most 10% dense field RMS.",
             budgets=matrix_capacity_by_budget(
                 dict(width=r["dimension"], candidate_id=r["id"], area_complete=r["area_complete"],
                      area_mm2=r["area_mm2"] if r["area_complete"] else r["area_lower_bound_mm2"],
                      rate_gvec_s=r["rate_gvec_s"], rms=r["worst_dense_rms"], energy_fj_mac=r["energy_fj_mac"])
                 for r in candidates))
        for (cap,band,slope,supply),candidates in sorted(capacity_groups.items())]
    status["scope"]="Pump caps limit local and union weight-comb frequency addresses. The native-I/O cap also requires N≤cap. The collected-idler cap applies to signed idler modes collected at each guide. Generated uncollected frequencies still require an optical rejection or tolerance model."
    status["optical_handoff"]="The native I/O columns count nominal teeth. The accuracy panels test one stage. Identical input and output optical encoding and second-stage operation require separate validation."
    status["area_boundary"]="Continuous useful TOPS/mm² and whole-copy useful TOPS on 50 and 100 mm². Incomplete optical site inventories give optimistic bounds on density and capacity."
    status["stress_probe"]="Unit-row signed matrix with rank one, exact output magnitude 10/sqrt(N), common code seed 2596; worst of two independent noisy measurements."
    save_json(root/"verification-summary.json",status)
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--summarize-only",action="store_true",help="Rebuild the report from saved independent audits")
    parser.add_argument("--limit",type=int,default=0,help="Cap interim audits; zero audits the complete finalist list")
    args=parser.parse_args()
    if args.workers < 1 or args.limit < 0:
        parser.error("Use positive workers and nonnegative audit limit")
    if args.summarize_only:
        collected = json.loads((args.root/"audited-programs.json").read_text())
        nominated = json.loads((args.root/"finalists.json").read_text())
        compared = summarize(args.root,collected,nominated)
    else:
        compared = update(args.root,args.workers,args.limit)
    print(f"{len(compared)} candidates have two independent panels.")
