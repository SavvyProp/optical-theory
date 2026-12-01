"""Tune output gain margins on two independent dense programs, then check new programs."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
import json
from pathlib import Path

from optimize_mvm import save_json,scalar
from packed_area_search import Design,probe


def run(args):
    root=args.directory
    with (root/"trials.jsonl").open() as stream:
        base=Design(**next(r["config"] for r in map(json.loads,stream) if r["id"]==args.id))
    # Deliberately mirror the direct-mask control in a tapped-reuse circuit.
    # The larger noise on sparse vectors is challenged separately after tuning.
    prefix="local-gain" if not args.compact_direct else "compact-direct"
    designs=[replace(base,resident=True,gain_db=g,photons=br,margin_db=m,weight_loss_db=.1,
                     tap=.25) for g in (24.,25.,26.) for br in (100000,140000) for m in (.12,.18)]
    if args.compact_direct:
        # Probe the compact one-guide schedules at three independently priced widths.
        designs=[replace(base,width=n,branches=1,issue_ps=p,dfg_visits=3,resident=False,
                 gain_db=g,photons=br,margin_db=m,slope=4.)
                 for n,p in ((32,1250),(40,1800),(48,2000))
                 for g in (25.5,27.,28.5) for br in (100000,180000) for m in (.06,.15)]
    groups={d:[] for d in designs}
    search_seeds=(88093,) if args.compact_direct else (88093,614777)
    with (root/(prefix+"-tuning.jsonl")).open("x",buffering=1) as log, ProcessPoolExecutor(args.workers) as pool:
        jobs={pool.submit(probe,d,s,24 if args.compact_direct else 32,"local_gain_tuning"):d for d in designs for s in search_seeds}
        for f in as_completed(jobs):
            d=jobs[f];r=f.result();groups[d].append(r)
            log.write(json.dumps(r,default=scalar,separators=(",",":"),allow_nan=False)+"\n")
    def rank(rows):
        worst_prec=max(r["two_stage_relative_field_rms"] for r in rows)
        worst_gain=min(r["minimum_projection_gain_db"] for r in rows)
        violation=max(0.,worst_prec-.1)+max(0.,-worst_gain)/8.
        return violation,max(r["energy_fj_mac_worst_stage"] for r in rows)
    chosen=sorted(designs,key=lambda c:rank(groups[c]))[:2]
    if args.compact_direct:
        chosen=[min((c for c in designs if c.width==n),key=lambda c:rank(groups[c])) for n in sorted({c.width for c in designs})]
    save_json(root/(prefix+"-nominations.json"),{"rule":"Minimize worst precision/gain violations across the tuning seeds. Then minimize worst per-stage core energy. The compact experiment promotes one design per width.",
             "tuning_seeds":search_seeds,"nominees":[dict(config=vars(c),id=groups[c][0]["id"],score=rank(groups[c])) for c in chosen]})
    jobs=[]
    for d in chosen:
        for s in (1609501,280931):jobs.append((d,s,64,"independent_matrix_panel",None))
        for name in ("complex_iq","cancel_one_output","one_hot"):jobs.append((d,1609501,32,"structured",name))
        jobs.append((d,1609501,4,"fresh_matrix_panel",None))
    blind_name="final-blind.jsonl" if not args.compact_direct else "compact-direct-blind.jsonl"
    with (root/blind_name).open("x",buffering=1) as log, ProcessPoolExecutor(args.workers) as pool:
        waiting=[pool.submit(probe,*job) for job in jobs]
        for f in as_completed(waiting):
            r=f.result();log.write(json.dumps(r,default=scalar,separators=(",",":"),allow_nan=False)+"\n")
    save_json(root/(prefix+"-status.json"),dict(complete=True,tuning_probes=len(search_seeds)*len(designs),blind_probes=len(jobs)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path);p.add_argument("id");p.add_argument("--workers",type=int,default=2)
    p.add_argument("--compact-direct",action="store_true")
    run(p.parse_args())
