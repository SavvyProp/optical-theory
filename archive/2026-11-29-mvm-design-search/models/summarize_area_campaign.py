"""Summarize complete nominal area ledgers separately from archival partial bounds."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime,timezone
from functools import lru_cache
import json
from math import sqrt
from pathlib import Path
import sys

from multiplier_area import (DEFAULT_AREA_BUDGETS_MM2, FOURIER, area_status, density_objectives,
                             fixed_area_metrics, fourier_area, matrix_capacity_by_budget)
from optimize_mvm import save_json
from loaded_tradeoffs import nondominated


def records(p):
    if p.is_file():
        with p.open() as stream:
            for line in stream:
                if line.endswith("\n"):
                    yield json.loads(line)


@lru_cache(maxsize=512)
def dfg_cold_penalty(n, m, slope, trip, histories, calls):
    # The single-band base ledger has a passive coherent-fill coupler. The
    # simulator programs an exact cold field but its original cold photon
    # charge did not divide by the injection-port transmission. Reprice
    # that initial field without changing the ensuing propagation or noise.
    sys.path.insert(0,str(FOURIER))
    from fourier64_register import TappedWeightStage  # loads the archived SFG modules
    from serial_terminal import design
    from inverse_program import COUPLING, PUMP_PHOTON_FJ
    delta=(trip-320)*.0299792458/2.2*.03
    theta,_=design(1,.756,m,.25+delta,.08+delta,.25+delta,.3+delta,groups=1)
    base=(theta[0]/(COUPLING*sqrt(slope)))**2*PUMP_PHOTON_FJ
    fraction=10**(-(.8+(.3+delta)*(m-1))/10)
    return float(base*fraction/(1.-fraction)*min(histories,calls)/(calls*n**2*.25))


def energy(r,family):
    value=r["energy_fj_mac_worst_stage"]
    if family=="single_band":
        c=r["config"];t=r["timing"]
        value+=dfg_cold_penalty(c["width"],c["dfg_visits"],c["slope"],
                               t["dfg_lap_ps"],t["dfg_pump_histories"],r["calls"])
    return value


@lru_cache(maxsize=1024)
def geometry_sensitivity(family,width,branches,period,visits,resident):
    from packed_area_search import GEOMETRIES, floorplan, geometry
    out={}
    for style,g in GEOMETRIES.items():
        try:
            if family=="two_band":
                _,f=geometry(width,branches,period,visits,resident,style)
            else:
                base=fourier_area(width,branches,period,visits,resident,include_ledger=True)
                f=floorplan(base["area_timing"],g,resident_weights=resident)
            out[style]=f["photonic_allocation_including_bare_gain_dies_mm2"]
        except ValueError:
            out[style]=None
    return out


def group_stats(selected,family):
    if not selected:return None
    stats=dict(seeds=sorted({r["seed"] for r in selected}),measurements=len(selected),
        calls_per_stream=sorted({r["calls"] for r in selected}),
        worst_stage_core_fj_mac_by_row=[round(energy(r,family),5) for r in selected],
        worst_stage_core_fj_mac=max(energy(r,family) for r in selected),
        worst_two_stage_relative_field_rms=max(r["two_stage_relative_field_rms"] for r in selected),
        minimum_projected_stage_gain_db=min(r["minimum_projection_gain_db"] for r in selected),
        clears_all_sampled_dense_or_profile_gates=all(
            r["two_stage_relative_field_rms"] <= .1 and r["minimum_projection_gain_db"] >= 0 for r in selected))
    stats["gain_shortfall_db"]=max(0.,-stats["minimum_projected_stage_gain_db"])
    for field in ("targeted_zero_field_rms","targeted_zero_field_max"):
        values=[r[field] for r in selected if r.get(field) is not None]
        if values:stats["worst_"+field]=max(values)
    return stats


def compact_fourier_review(root, budgets=DEFAULT_AREA_BUDGETS_MM2):
    """Compare simulated two-tone operating points at matched width, workload and conversion assumptions."""
    folder=root/"semantic"/"compact-fourier"
    settings=defaultdict(list)
    for path in sorted(folder.glob("*.json")):
        if not path.name.startswith(("tight-","two-tone-","tight64-","twotone-")):
            continue
        r=json.loads(path.read_text())
        if "two_tone_weak_coefficients" not in r or not r["floorplan"]["area_complete"]:
            continue
        p=r["params"]
        key=json.dumps({k:v for k,v in p.items() if k not in ("out","seed")},sort_keys=True)
        settings[key].append((path,r))
    pools=defaultdict(list)
    for key,rows in settings.items():
        p=json.loads(key)
        cohort=(p["width"],p["slope"],p["fresh"],p["calls"],p.get("inputs") or "dense",
                p["weight_loss"],p["tone_loss"])
        gain=min(r["gain_db"] for _,r in rows)
        rms=max(r["rms"] for _,r in rows)
        pools[cohort].append(dict(files=[str(path.relative_to(root)) for path,_ in rows],
            matrix_seeds=sorted({r["params"]["seed"] for _,r in rows}),area_mm2=rows[0][1]["area_mm2"],
            rate_gvector_s=1000./p["period"],core_fj_mac=max(max(r["core_fj_mac"]) for _,r in rows),
            rms=rms,minimum_gain_db=gain,gain_shortfall_db=max(0.,-gain),
            meets_sampled_targets=rms<=.10 and gain>=0,
            **fixed_area_metrics(p["width"]**2, 1000/p["period"], rows[0][1]["area_mm2"], budgets_mm2=budgets)))
    return [dict(family="simultaneous_two_tone",width=n,slope=s,workload="fresh" if fresh else "repeated",
                 calls=[calls],input_profile=profile,weight_return_loss_db=loss,read_tone_return_loss_db=tone,
                 nondominated=nondominated(points,review_objectives),
                 largest_matrix_by_budget=matrix_capacity_by_budget(
                     [dict(point, width=n, rate_gvec_s=point["rate_gvector_s"]) for point in points], budgets))
            for (n,s,fresh,calls,profile,loss,tone),points in sorted(pools.items())]


def review_objectives(p):
    return (p["core_fj_mac"],p["rms"],p["gain_shortfall_db"],*density_objectives(p))


def loaded_capacity_report(candidates, budgets=DEFAULT_AREA_BUDGETS_MM2):
    """Width of one Fourier layout, with each workload's sampled optical evidence alongside it."""
    groups = defaultdict(list)
    for r in candidates:
        for workload in ("fresh", "repeated"):
            stats = r[workload + "_dense"]
            if stats:
                groups[workload, r["slope"]].append(dict(
                    id=r["id"], family=r["family"], delivery=r["delivery"], width=r["width"],
                    area_mm2=r["area_mm2"], area_complete=r["area_complete"], rate_gvec_s=r["gvector_s"],
                    worst_core_fj_mac=stats["worst_stage_core_fj_mac"],
                    field_rms=stats["worst_two_stage_relative_field_rms"],
                    min_gain_db=stats["minimum_projected_stage_gain_db"],
                    matrix_seeds=stats["seeds"], calls_per_stream=stats["calls_per_stream"],
                    meets_sampled_targets=stats["clears_all_sampled_dense_or_profile_gates"]))
    result = []
    for (workload, slope), points in sorted(groups.items()):
        qualified = [p for p in points if p["meets_sampled_targets"] and len(p["matrix_seeds"]) >= 2]
        result.append(dict(workload=workload, slope=slope,
                           loaded=matrix_capacity_by_budget(points, budgets),
                           meets_targets_on_multiple_seeds=matrix_capacity_by_budget(qualified, budgets)))
    return result


def summarize(root):
    trials_by_family={}; by_id=defaultdict(list); compact=[]
    campaign=json.loads((root/"campaign.json").read_text())
    budgets=campaign.get("area_budgets_mm2", DEFAULT_AREA_BUDGETS_MM2)
    start=datetime.fromisoformat(campaign["started_utc"]).timestamp()
    stop=datetime.fromisoformat(campaign["deadline_utc"]).timestamp()
    # Bucket completed search evaluations. Calibration and validation records
    # are counted separately so they cannot hide a gap in candidate generation.
    minutes=[Counter() for _ in range(int((stop-start+59)//60))]
    post=Counter()
    def record_time(timestamp,lane):
        if start<=timestamp<stop:
            minutes[int((timestamp-start)//60)][lane]+=1
        elif timestamp>=stop:
            post[lane]+=1
    for family,folder in (("single_band","native-numerical"),("two_band","packed-numerical")):
        base=root/folder
        logs=["trials.jsonl","holdouts.jsonl","matched-delivery.jsonl","local-gain-tuning.jsonl",
              "final-blind.jsonl","brightness-challenge.jsonl","compact-direct-tuning.jsonl","compact-direct-blind.jsonl",
              "matrix-challenge.jsonl","matrix-scale-challenge.jsonl"]
        logs.extend(p.name for p in base.glob("selected-*.jsonl"))
        actual=[r for p in logs for r in records(base/p) if "energy_fj_mac_worst_stage" in r]
        trials_by_family[family]=dict(loaded_records=len(actual),designs=len({r["id"] for r in actual}),
                                     classes=dict(Counter(r.get("holdout") or r.get("heldout_probe_profile") or r["kind"] for r in actual)))
        for r in actual:
            by_id[(family,r["id"])].append(r)
            record_time(datetime.fromisoformat(r["finished_utc"]).timestamp(),
                        family+("_search" if r["kind"]=="search" else "_audit"))
    for (family,key),rows in by_id.items():
        first=rows[0];c=first["config"]
        dense=[r for r in rows if r["kind"] in ("search","independent_matrix_panel") or r.get("holdout")=="independent_dense"]
        fresh=[r for r in rows if r["kind"]=="fresh_matrix_panel"]
        a=dict(id=key,family=family,width=c["width"],branches=c["branches"],delivery="resident" if c["resident"] else "direct",
               area_mm2=first["area_mm2"],area_status=area_status(first["area_mm2"]),gvector_s=first["rate_gvec_s"],slope=c["slope"],
               **fixed_area_metrics(c["width"]**2, first["rate_gvec_s"], first["area_mm2"],
                                    area_complete=first["area_complete"], budgets_mm2=budgets),
               area_sensitivity_mm2=geometry_sensitivity(family,c["width"],c["branches"],c["issue_ps"],c["dfg_visits"],c["resident"]),
               config=c,repeated_dense=group_stats(dense,family),fresh_dense=group_stats(fresh,family),
               local_gain_tuning=group_stats([r for r in rows if r["kind"]=="local_gain_tuning"],family),
               repeated_dense_32=group_stats([r for r in dense if r["calls"]==32],family),
               repeated_dense_64=group_stats([r for r in dense if r["calls"]==64],family))
        for label in ("complex_iq","cancel_one_output","one_hot"):
            a[label]=group_stats([r for r in rows if r["kind"]!="matrix_stress" and (r.get("holdout") or r.get("heldout_probe_profile"))==label],family)
        for matrix in ("dense","complex","orthogonal","correlated","dense_contractive","correlated_contractive"):
            a[matrix+"_matrix_challenge"]=group_stats([r for r in rows if r["kind"]=="matrix_stress" and r.get("matrix_profile")==matrix],family)
        compact.append(a)
    save_json(root/"loaded-area-candidates.json",compact)
    winners={}; tradeoffs=defaultdict(list); review=defaultdict(list); across_widths=defaultdict(list)
    def select(label,row,value):
        if label not in winners or value<winners[label][0]:winners[label]=(value,row)
    for r in compact:
        d=r["repeated_dense"];f=r["fresh_dense"]
        split=(r["width"],r["area_status"],r["slope"])
        for label,part,credible in (("repeated",d,d),("independent_repeated",d,d and len(d["seeds"])>=2),("fresh",f,f),
                                  ("independent_fresh",f,f and len(f["seeds"])>=2)):
            if not credible:continue
            point=dict(id=r["id"],family=r["family"],width=r["width"],delivery=r["delivery"],
                       area_mm2=r["area_mm2"],rate_gvector_s=r["gvector_s"],core_fj_mac=part["worst_stage_core_fj_mac"],
                       rms=part["worst_two_stage_relative_field_rms"],minimum_gain_db=part["minimum_projected_stage_gain_db"],
                       gain_shortfall_db=part["gain_shortfall_db"],
                       meets_sampled_targets=part["clears_all_sampled_dense_or_profile_gates"],
                       matrix_seeds=part["seeds"],vectors_per_stream=part["calls_per_stream"],
                       useful_tops=r["useful_tops"],useful_tops_per_mm2=r["useful_tops_per_mm2"],fixed_area=r["fixed_area"])
            key=(r["width"],r["slope"],label,r["delivery"],tuple(part["calls_per_stream"]))
            review[key].append(point)
            across_widths[key[1:]].append(point)
            if label=="repeated" or not point["meets_sampled_targets"]:continue
            select((*split,label,"energy"),r,(part["worst_stage_core_fj_mac"],r["area_mm2"]))
            select((*split,label,"useful TOPS/mm2"),r,(-r["useful_tops_per_mm2"],part["worst_stage_core_fj_mac"]))
            values=review_objectives(point)
            group=tradeoffs[key]
            if any(all(x<=y for x,y in zip(v,values)) for v,_ in group):
                continue
            group[:]=[(v,p) for v,p in group if not all(x<=y for x,y in zip(values,v))]
            group.append((values,point))
    save_json(root/"numerical-area-pareto.json",[
        dict(width=n,slope=s,workload=work,delivery=delivery,calls=list(calls),
             nondominated=sorted((p for _,p in front),key=lambda p:-p["useful_tops_per_mm2"]))
        for (n,s,work,delivery,calls),front in sorted(tradeoffs.items())])
    save_json(root/"numerical-area-review.json",[
        dict(width=n,slope=s,workload=work,delivery=delivery,calls=list(calls),
             nondominated=nondominated(points,review_objectives))
        for (n,s,work,delivery,calls),points in sorted(review.items())]+compact_fourier_review(root,budgets))
    save_json(root/"numerical-density-across-widths.json",[
        dict(slope=s,workload=work,delivery=delivery,calls=list(calls),
             nondominated=nondominated(points,review_objectives))
        for (s,work,delivery,calls),points in sorted(across_widths.items())])
    audited=(root/"numerical"/"verification-summary.json")
    status=dict(utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),loaded=trials_by_family,
                largest_loaded_matrix_by_budget=loaded_capacity_report(compact, budgets),
                split_winners=[dict(width=group[0],area_status=group[1],slope=group[2],workload=group[3],
                    preference=group[4],id=row["id"],family=row["family"]) for group,(_,row) in sorted(winners.items())],
                nominal_area_excludes="External sources, electronics and packaging",
                area_sensitivity="Geometric sensitivity uses the archive's compact/nominal/loose site and routing allocations. Null means a delay path cannot fit those component lengths on this calendar. Loaded numerical physics is evaluated at nominal assumptions.",
                core_energy_excludes="Electrical clocks and drivers, fixed amplifier bias, stabilization and calibration.",
                pricing="Single-band records reprice startup of the physical fixed DFG coherent-fill coupler. The packed design allocates a variable DFG fill coupler and has no passive cold insertion penalty.",
                independent_panel_rule="At least two distinct matrix seeds and no observed target failure among the dense tests for the indicated workload. Single-seed fresh rows have actual matrix changes each call but lower independent coverage.",
                stress_rule="Complex, sparse, and targeted-zero profiles reported separately for the same physical settings. The dense criterion is 10% RMS and nonnegative sampled gain in both stages.")
    controls=Counter();areas=Counter();workers=Counter();families=Counter();unique=set();segments={}
    for name in ("numerical","numerical-continuation"):
        directory=root/name
        if not directory.is_dir():continue
        counts=Counter();marker=directory/"status.json"
        metadata=json.loads(marker.read_text()) if marker.exists() else {}
        origin=(start if metadata.get("timing_note") else
                datetime.fromisoformat(metadata["started_utc"]).timestamp() if metadata.get("started_utc") else None)
        for p in sorted(directory.glob("*/trials.jsonl")):
            for row in records(p):
                if "result" not in row:
                    controls["errors"]+=1
                    continue
                counts[p.parent.name]+=1
                workers[p.parent.name]+=1; controls["evaluations"]+=1
                unique.add((row["provider"],row["dimension"],row["id"]))
                areas[row["footprint"]["area_status"]]+=1
                families[row["result"].get("architecture",row["provider"])]+=1
                if origin is not None:
                    record_time(origin+row["elapsed_seconds"],name+"_search")
        segments[name]=dict(workers=dict(counts),evaluations=sum(counts.values()),seed=metadata.get("seed"),
                started_utc=metadata.get("started_utc"),finished_utc=metadata.get("finished_utc"),
                last_durable_utc=metadata.get("last_durable_utc"),
                status=metadata.get("status","complete" if metadata.get("complete") else "running"))
    controls["distinct_provider_width_programs"]=len(unique)
    status["archival_screen"]=dict(counts=dict(controls),workers=dict(workers),families=dict(families),
        segments=segments,area_status=dict(areas),independently_verified=(json.loads(audited.read_text())["verified"] if audited.exists() else 0))
    if segments.get("numerical-continuation",{}).get("status")=="complete":
        import csv
        from tooth_budget_validate import shortlist
        picks=shortlist(root/"numerical",(root/"numerical-continuation",))
        save_json(root/"cross-seed-archival-finalists.json",picks)
        verified=root/"numerical"/"verified.csv"
        with verified.open() as fp:
            audited_ids={r["id"] for r in csv.DictReader(fp)}
        status["archival_screen"]["cross_seed_finalists"]=len(picks)
        status["archival_screen"]["cross_seed_finalists_with_two_audits"]=sum(p["id"] in audited_ids for p in picks)
    save_json(root/"numerical-activity.json",dict(started_utc=campaign["started_utc"],deadline_utc=campaign["deadline_utc"],
        scope="Durable completed numerical search and evaluation records. Initial setup, LLM reasoning and other semantic study files are outside this audit.",
        completed_after_dispatch_window=dict(post),minutes=[dict(minute=i+1,**counts) for i,counts in enumerate(minutes)]))
    status["completion_timing"]=dict(in_window=dict(sum(minutes,Counter())),in_flight_finished_after_deadline=dict(post))
    cutoff=root/"numerical-cutoff.json"
    if cutoff.exists():
        status["completion_timing"]["archival_validation_at_cutoff"]=json.loads(cutoff.read_text())["archival_validation"]
    save_json(root/"numerical-area-summary.json",status)
    return status


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    s=summarize(p.parse_args().root)
    print(json.dumps(dict(loaded=s["loaded"],archival=s["archival_screen"]["counts"],winners=len(s["split_winners"]))))
