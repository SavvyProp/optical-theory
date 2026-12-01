"""Choose search finalists and re-evaluate regenerated fields on independent matrices."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path

from optimize_mvm import native_width, open_result, scalar, trial_density, usable
from multiplier_area import estimate_trial_area
from refine_mvm import resources


FINAL_SEED = 1837429


def records(path):
    with open_result(path) as stream:
        for line in stream:
            if line.endswith("\n"):
                yield json.loads(line)


def normalize(row):
    if "provider" not in row and "result" in row:
        if "width" in row["config"] and row["config"].get("kind")=="masked":
            return dict(row,provider="search_hankel")
        family = "selective SFG" if "walk" in row["config"] else "wide"
        return dict(row,provider="search_archive",config=dict(design=family,settings=row["config"]))
    return row


def properties(row):
    c, r = row["config"], row["result"]
    s = c.get("settings",c)
    provider = row["provider"]
    if provider == "search_rows":
        family = "rows "+c["encoding"]
    elif provider == "search_real_ring":
        family = "chirped real ring"
    elif provider == "search_hankel":
        family = "circular SFG" if c.get("cyclic") else ("Hankel carry" if c.get("carry",1)>1 else "Hankel passive")
    elif c.get("design") in ("wide","wide robust"):
        family = "column tiles full range" if s["wide"] else "column tiles narrow range"
    else:
        family = c.get("design",provider)
    pitch = r.get("pump_pitch_ghz",50.)
    teeth = r.get("pump_teeth",r.get("spectral_teeth",r.get("teeth")))
    span = r.get("pump_span_per_guide_thz",r.get("spectral_span_thz",r.get("pump_span_thz",(teeth-1)*pitch/1000)))
    batch = s.get("batch",1)
    return family,s.get("slope",0),r["rate_gvec_s"],span,batch


def fingerprint(row):
    content = json.dumps([row["provider"],row["config"]],sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def choose(paths):
    winners = {}
    def select(label, score, row):
        if label not in winners or score < winners[label][0]:
            winners[label] = (score,row)
    for path in paths:
        for raw in records(path):
            row = normalize(raw)
            r = row.get("result",{})
            if not usable(r):
                continue
            family,slope,rate,span,batch = properties(row)
            if batch > 1 and batch not in (2,3,6):
                continue
            s = row["config"].get("settings",row["config"])
            packet = r.get("packet_ps",20)
            source = "bounded initial source" if s.get("input_headroom",3.)<2.99 else "nominal launch"
            g = ("nominal", family, slope, rate, "wide spectrum" if span>6.5 else "6.5 THz", batch,
                 packet,source,s.get("lock","passive"))
            if r["rms"] <= .100:
                select(g,(r["energy_fj_mac"],r["guides"]),row)
                footprint=row.get("footprint") or estimate_trial_area(r)
                density = row.get("throughput_density") or trial_density(row)
                if density["useful_tops_per_mm2"] is not None:
                    # Permit different issue rates to compete for the same chip area.
                    comparable = (family, slope, *g[4:], footprint["area_basis"], footprint["area_complete"])
                    select(("throughput density", *comparable),
                           (-density["useful_tops_per_mm2"], r["energy_fj_mac"]), row)
                    for point in density["fixed_area"]:
                        select(("fixed area TOPS", point["budget_mm2"], *comparable),
                               (-point["useful_tops"], -density["useful_tops_per_mm2"], r["energy_fj_mac"]), row)
                        if point["copies"]:
                            area = footprint["area_mm2"] if footprint["area_complete"] else footprint["area_lower_bound_mm2"]
                            select(("largest native matrix", point["budget_mm2"], *comparable),
                                   (-native_width(row), area, -rate), row)
                if rate == 1 and batch==1:
                    select(("guides",*g[1:]),(r["guides"],r["energy_fj_mac"]),row)
            if r["rms"] <= .085 and rate == 1 and batch == 1:
                select(("8.5% precision",*g[1:]),r["energy_fj_mac"],row)
            if family == "column tiles full range":
                err = max(r.get("inrange_crest_worst_code_regenerated_rms",float("inf")),
                          r["full_range_positive_relative_error"],r["rms"],r["null_absolute_rms"])
                select(("stress best",slope,rate),err,row)
                if err <= .101:
                    select(("stress target",slope,rate),(r["energy_fj_mac"],r["guides"]),row)
    picks = {}
    for label,(_,row) in winners.items():
        key = fingerprint(row)
        if key not in picks:
            picks[key] = dict(id=key,provider=row["provider"],config=row["config"],categories=[],screen=row["result"])
        picks[key]["categories"].append(list(label))
    def priority(rec):
        family,slope,rate,span,batch = properties(dict(rec,result=rec["screen"]))
        return (rate!=1.,span>6.5,batch>1,
                not any(cat[0]=="nominal" or cat[0]=="stress target" for cat in rec["categories"]),
                family,slope,rec["screen"]["energy_fj_mac"])
    return sorted(picks.values(),key=priority)


def verify(row,seed):
    module = importlib.import_module(row["provider"])
    r = module.validate(row["config"],seed)
    challenge = getattr(module,"challenge",None)
    stress = challenge(row["config"],seed) if challenge is not None else {}
    if not stress:
        stress = r.get("structured",r.get("structured_tests",r.get("challenge",r.get("challenge_cases",{}))))
    if not usable(r):
        raise ValueError("Validation requires a full, feasible propagation result")
    counts = resources(dict(row,result=r))
    return dict(id=row["id"],provider=row["provider"],config=row["config"],seed=seed,
                result=r,resources=counts,stress=stress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action",required=True)
    select = sub.add_parser("choose")
    select.add_argument("logs",nargs="+",type=Path)
    select.add_argument("--output",required=True,type=Path)
    test = sub.add_parser("audit")
    test.add_argument("shortlist",type=Path)
    test.add_argument("--output",required=True,type=Path)
    test.add_argument("--seed",default=FINAL_SEED,type=int)
    test.add_argument("--family",help="filter by substring of the first category family")
    test.add_argument("--limit",default=0,type=int)
    test.add_argument("--stress-only",action="store_true",help="evaluate the shared structured-input panel on the same configurations")
    args = parser.parse_args()
    if args.action=="choose":
        chosen = choose(args.logs)
        args.output.write_text(json.dumps(chosen,default=scalar,indent=2)+"\n")
        print(f"{len(chosen)} distinct finalist configurations")
    else:
        done = {(r["id"],r["seed"]) for r in records(args.output)} if args.output.is_file() else set()
        rows = [r for r in json.loads(args.shortlist.read_text()) if (r["id"],args.seed) not in done
                and (not args.family or args.family in str(r.get("categories",[])))]
        with args.output.open("a",buffering=1) as out:
            for row in rows[:args.limit or None]:
                try:
                    if args.stress_only:
                        from refinement_stress import challenge as shared_challenge
                        r = dict(id=row["id"],provider=row["provider"],config=row["config"],seed=args.seed,
                                 stress=shared_challenge(row["provider"],row["config"],args.seed))
                    else:
                        r = verify(row,args.seed)
                except (AssertionError,ArithmeticError) as error:
                    rejected = args.output.with_name(args.output.stem+"-rejections.jsonl")
                    with rejected.open("a") as issues:
                        issues.write(json.dumps(dict(id=row["id"],provider=row["provider"],
                                                     config=row["config"],seed=args.seed,error=repr(error)))+"\n")
                    continue
                out.write(json.dumps(r,default=scalar,allow_nan=False,separators=(",",":"))+"\n")
                print(r["id"],r.get("result",{}).get("architecture","structured panel"),flush=True)


if __name__=="__main__":
    main()
