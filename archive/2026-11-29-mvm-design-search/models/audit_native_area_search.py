"""Select area/energy tradeoffs on training data and stress the loaded native interface."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path
import time

from optimize_mvm import save_json, scalar
from run_native_area_search import Design, run_probe
from loaded_tradeoffs import capacity_nominees, loaded_objectives, review_front
from multiplier_area import DEFAULT_AREA_BUDGETS_MM2


def nominate(rows, budgets=DEFAULT_AREA_BUDGETS_MM2):
    """Nominate cross-width capacity leaders and within-width optical tradeoffs."""
    groups=defaultdict(list)
    for r in rows:
        if r["kind"]!="search":
            continue
        cfg=r["config"]
        groups[cfg["width"],cfg["resident"],cfg["slope"]].append(r)
    top = {}
    for family, group in groups.items():
        for r in review_front(group):
            top[r["id"]]=r
    widest = capacity_nominees([r for group in groups.values() for r in group], budgets)
    for r in widest:
        top.pop(r["id"], None)
    return widest + sorted(top.values(), key=lambda r:(r["energy_fj_mac_worst_stage"],loaded_objectives(r)[3:]))


def audit(args):
    root=args.directory
    panel=root/"holdouts.jsonl"
    deadline=datetime.fromisoformat(args.deadline_utc).timestamp()
    profiles=("independent_dense","complex_iq","one_hot","cancel_one_output","fresh_matrix_panel")
    done=set(); inflight={}; counts=Counter()
    if panel.exists():
        for line in panel.read_text().splitlines():
            record=json.loads(line)
            done.add((record["id"],record["holdout"]))
            counts[record["holdout"]]+=1
    with panel.open("a",buffering=1) as log, ProcessPoolExecutor(args.workers) as pool:
        while time.time()<deadline or inflight:
            with (root/"trials.jsonl").open() as reader:
                rows=[json.loads(line) for line in reader if line.endswith("\n")]
            candidates=nominate(rows,getattr(args,"area_budgets_mm2",DEFAULT_AREA_BUDGETS_MM2))
            # Finish all five profiles on the best candidates, and cycle among
            # footprint classes and matrix widths as new physics results arrive.
            jobs=[(r,p) for r in candidates for p in profiles if (r["id"],p) not in done
                  and not any(v[0]==r["id"] and v[1]==p for v in inflight.values())]
            while jobs and len(inflight)<args.workers and time.time()<deadline:
                r,profile=jobs.pop(0); cfg=Design(**r["config"])
                kind="fresh_matrix_panel" if profile=="fresh_matrix_panel" else "structured_holdout"
                count=4 if kind=="fresh_matrix_panel" else max(32,ceil(cfg.width/2)) if profile=="one_hot" else 32
                probe=profile if profile in ("complex_iq","one_hot","cancel_one_output") else None
                f=pool.submit(run_probe,cfg,args.seed,count,kind,probe)
                inflight[f]=r["id"],profile,r
            if not inflight:
                if time.time()>=deadline:
                    break
                time.sleep(3)
                continue
            finished,_=wait(inflight,timeout=10,return_when=FIRST_COMPLETED)
            for f in finished:
                key,profile,training=inflight.pop(f)
                r=f.result()
                r.update(holdout=profile,search_seed=training["seed"])
                done.add((key,profile));counts[profile]+=1
                log.write(json.dumps(r,default=scalar,allow_nan=False,separators=(",",":"))+"\n")
            save_json(root/"holdout-status.json",dict(updated_utc=datetime.now(timezone.utc).isoformat(),
                      complete=False,profiles=dict(counts),tested_designs=len({key for key,_ in done})))
    save_json(root/"holdout-status.json",dict(updated_utc=datetime.now(timezone.utc).isoformat(),
              complete=True,profiles=dict(counts),tested_designs=len({key for key,_ in done})))


def selected(args):
    root=args.directory
    evaluator=run_probe
    if args.two_band:
        from packed_area_search import probe
        evaluator=probe
    with (root/"trials.jsonl").open() as stream:
        base=next(row for row in map(json.loads,stream) if row["id"]==args.selected)
    config=Design(**base["config"])
    filename=root/("selected-"+args.selected+".jsonl")
    deadline=datetime.fromisoformat(args.deadline_utc).timestamp()
    # Prioritize the independent fresh panels that bear directly on the
    # reported fresh-matrix cost, then try held-out sparse/cancellation data.
    jobs=[(seed,4,"fresh_matrix_panel",None) for seed in (175127,268065)]
    jobs+=[(175127,32,"selected_holdout",p) for p in ("one_hot","cancel_one_output","complex_iq")]
    with filename.open("a",buffering=1) as out, ProcessPoolExecutor(args.workers) as pool:
        with filename.open() as stream:
            completed={(r["seed"],r["kind"],r.get("heldout_probe_profile")) for r in map(json.loads,stream)}
        jobs=[j for j in jobs if (j[0],j[2],j[3]) not in completed]
        pending={}
        while (jobs and time.time()<deadline) or pending:
            while jobs and len(pending)<args.workers and time.time()<deadline:
                entry=jobs.pop(0)
                pending[pool.submit(evaluator,config,*entry)]=entry
            if not pending:break
            ready,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
            for result in ready:
                pending.pop(result);row=result.result()
                out.write(json.dumps(row,default=scalar,allow_nan=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--directory",type=Path,required=True)
    ap.add_argument("--deadline-utc",required=True)
    ap.add_argument("--workers",type=int,default=2)
    ap.add_argument("--seed",type=int,default=4271183)
    ap.add_argument("--area-budgets-mm2",type=float,nargs="+",default=DEFAULT_AREA_BUDGETS_MM2)
    ap.add_argument("--selected",help="Prioritize blind fresh and structured probes for one published candidate.")
    ap.add_argument("--two-band",action="store_true",help="Evaluate the selected design on the two-band physical circuit.")
    args=ap.parse_args()
    if args.selected:
        selected(args)
    else:
        audit(args)
