"""Run a timed architecture search with hard pump tooth, pitch and bandwidth limits."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib
import json
from math import sqrt
import subprocess
import sys
import os
from pathlib import Path
import time

for env_name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env_name] = "1"

import numpy as np
from optimize_mvm import save_json, scalar, usable
from multiplier_area import DEFAULT_AREA_BUDGETS_MM2, estimate_trial_area, fixed_area_metrics
from tooth_budget import CAPS, eligibility, spectrum

WORKERS = ("rows128", "rows256", "hankel128", "hankel256", "stripes128", "stripes256", "archive128", "controls128")
SEARCH_SEED = 281415
CLOCK = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")


def native(value):
    return value.item() if isinstance(value, np.generic) else value


def select(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def provider_for(worker):
    if worker.startswith("rows"):
        return "search_rows"
    if worker.startswith("stripes"):
        return "capacity_stripes"
    return {"hankel128":"search_hankel","hankel256":"capacity_hankel",
            "archive128":"search_archive","controls128":"search_archive"}[worker]


def propose(worker, mod, rng, parent, n):
    if worker.startswith("rows") or worker.startswith("stripes"):
        rate = select(rng,(1.,1.,1.,1.,.25))
        pitch = 6400./n
        layouts = mod.capacity_schedules(n,pitch,516,6.5,rate)
        if not layouts:
            raise ValueError("No timing-feasible row schedules")
        # Sample each distinct tooth count directly, even when many layouts share a count.
        geometry = select(rng,sorted({(x["encoding"],x["rows"],x.get("columns",n)) for x in layouts}))
        layout = dict(select(rng,[x for x in layouts if (x["encoding"],x["rows"],x.get("columns",n))==geometry]))
        values = dict(slope=(1.,4.), read_rms=(.055,.065,.07,.075,.08,.085,.09,.095,.10),
                      power_scale=(.4,.63,.8,1.,1.25,1.6), calibration=("depth",),
                      input_headroom=(sqrt(3),3.), hop_db=(.2,.2,.2,.5))
        if parent is None:
            c = dict(layout,clip=3.,**{k:select(rng,v) for k,v in values.items()})
        else:
            c = dict(parent)
            if rng.random()<.42:
                c.update(layout)
            for key in rng.choice(list(values),size=int(rng.integers(1,4)),replace=False):
                c[key] = select(rng,values[key])
        if c["encoding"]=="iq" and rng.random()<.2:
            c["projection"]="single"
        else:
            c.pop("projection",None)
        return c
    if worker=="hankel128":
        if parent and rng.random()<.64:
            c = dict(parent)
        else:
            c = dict(kind="masked", width=select(rng,(32,64,128)),rate=select(rng,(1.,1.,1.,.25)),
                     reuse=select(rng,(8,16,32,64)),stages=select(rng,(2,4,8,16)),
                     carry=select(rng,(4,8,16,32)),signs="golay",output_signs="golay",compiler="fourier",
                     block_calibration=True,receiver_share=1,input_headroom=select(rng,(sqrt(3),3.)),
                     lock=select(rng,("pilot","passive")),slope=select(rng,(1.,4.)),read_rms=.075,pump_scale=1.)
            c["cyclic"] = bool(rng.integers(2))
            c["charge"] = bool(not c["cyclic"] and rng.random()<.22)
        axes = dict(width=(32,64,128),reuse=(4,8,16,32,64),stages=(2,4,8,16),
                    carry=(1,4,8,16,32,64),lock=("pilot","passive"),receiver_share=(1,2,4),
                    read_rms=(.055,.065,.07,.075,.08,.085,.09),pump_scale=(.6,.75,.9,1.,1.15))
        k=select(rng,tuple(axes))
        c[k]=select(rng,axes[k])
        c["carry"]=min(c["reuse"],c["width"]//2,c["carry"])
        return c
    if worker=="hankel256":
        return mod.propose(rng,parent)
    options=("wide","wide robust","selective SFG") if worker=="archive128" else ("native DFG","pair")
    return mod.propose(rng,parent,options)


def starts(worker, n):
    if worker=="hankel256":
        return [dict(kind=kind,width=w,size=n,rate=1.,pitch_ghz=25.,slope=slope,reuse=32,stages=8,
                     carry=carry,read_rms=.075,pump_scale=1.0,lock="pilot",charge=local,clip=3.,
                     input_headroom=sqrt(3))
                for kind,w,local in (("dual",256,False),("circular",256,False),
                                     ("ordinary",128,True),("ordinary",256,False),
                                     ("circular",128,True),("ordinary",64,True))
                for slope in (1.,4.) for carry in (16,32)]
    if worker.startswith("stripes"):
        return [dict(encoding=enc,rows=rows,columns=col,group=n//2,rate=1.,topology="ring",
                     stations=(n//2)//(4*rows),dimension=n,data_pitch_ghz=6400./n,
                     slope=slope,read_rms=.075,power_scale=1.,calibration="depth",hop_db=.2,
                     clip=3.,input_headroom=sqrt(3))
                for enc,rows,col in (("iq",4,64),("iq",2,64),("real",2,64),("real",2,32),("iq",4,n//2))
                for slope in (1.,4.)]
    if worker=="rows256":
        return [dict(encoding=enc,rows=rows,group=group,rate=1.,topology="ring",stations=group//(4*rows),
                     dimension=n,data_pitch_ghz=25.,slope=s,calibration="depth",clip=3.,
                     input_headroom=sqrt(3),hop_db=.2,power_scale=1.,read_rms=noise)
                for enc,rows in [("iq",4),("real",1),("iq",2),("real",2)] for group in [64,128,256]
                for s,noise in ((4.,.08),(1.,.085))]
    if worker not in ("rows128","hankel128","archive128"):
        return []
    historic = Path(__file__).resolve().parents[1]/"results/mvm-hour/representative-candidates.json"
    if not historic.is_file():
        return []
    seeds=[]
    for rec in json.loads(historic.read_text()):
        c=rec["config"];source=rec["provider"]
        if source=="search_archive" and c["design"]=="bounded launch":
            source="search_rows";c=c["settings"]
        if source!=provider_for(worker):
            continue
        if source=="search_hankel" and c.get("kind")!="masked":
            continue
        if source=="search_archive" and c["design"] not in ("wide","wide robust","selective SFG"):
            continue
        cfg=c.get("settings",c)
        if cfg.get("slope") in (1.,4.) and cfg.get("rate")==1.:
            seeds.append(c)
    return seeds


def parts_vector(r, area):
    parts=r["parts"]
    rx=parts.get("balanced_receivers",0)+parts.get("balanced_phase_monitors",0)
    holds=parts.get("hold_cells",parts.get("held_samples",0))
    allocation = area["area_mm2"] if area["area_complete"] else area["area_lower_bound_mm2"]
    # Each tournament holds width and rate fixed; smaller area then maps
    # monotonically to higher density and at least as many whole copies.
    return r["energy_fj_mac"],r["rms"],r["guides"],rx,holds,allocation if allocation is not None else float("inf")


def logline(out,row):
    out.write(json.dumps(row,default=scalar,allow_nan=False,separators=(",",":"))+"\n")


def worker_loop(worker, root, seed, seconds, caps):
    n=int(worker[-3:]); provider=provider_for(worker)
    mod=importlib.import_module(provider)
    rng=np.random.default_rng(seed+WORKERS.index(worker)+1)
    directory=root/worker; directory.mkdir()
    warm=starts(worker,n);rng.shuffle(warm)
    model_hash=hashlib.sha256(Path(mod.__file__).read_bytes()).hexdigest()
    seen=set(); front=defaultdict(list); counts=Counter(); rejected=Counter()
    duplicate_streak=0
    save_json(directory/"status.json",dict(ready=True,complete=False))
    while not (root/"status.json").exists():
        time.sleep(.025)
    run_status=json.loads((root/"status.json").read_text())
    start=run_status["monotonic_start"]
    deadline=run_status.get("monotonic_deadline",start+seconds)
    if time.monotonic()<start:
        time.sleep(start-time.monotonic())
    with (directory/"trials.jsonl").open("x",buffering=1) as out:
        while time.monotonic()<deadline:
            try:
                parents=tuple(front)
                parent=None
                if parents and rng.random()<.68:
                    group=select(rng,parents)
                    pool=front[group]
                    if rng.random()<.50:
                        tournament=[select(rng,pool) for _ in range(4)]
                        parent=min(tournament,key=lambda item:(item[0][-1],item[0][0]))[1]
                    else:
                        parent=select(rng,pool)[1]
                c=warm.pop() if warm and rng.random()<.40 else propose(worker,mod,rng,parent,n)
                key=json.dumps(c,sort_keys=True,default=scalar)
                if key in seen:
                    counts["duplicates_skipped"]+=1
                    duplicate_streak+=1
                    if duplicate_streak>100:
                        time.sleep(.01)
                    continue
                duplicate_streak=0
                seen.add(key)
                geom=spectrum(provider,c,n)
                matched,band=eligibility(geom,caps)
                if not matched:
                    rejected[band if band not in ("6.5 THz","12.8 THz") else "tooth ceiling"]+=1
                    continue
                data=c.get("settings",c)
                if worker!="controls128" and (data.get("slope") not in (1.,4.) or data.get("rate") not in (.25,1.)):
                    rejected["unmatched conversion or throughput"]+=1
                    continue
                r=mod.evaluate(c,seed)
                teeth=r.get("pump_teeth",r.get("spectral_teeth",r.get("teeth")))
                if teeth is not None and teeth!=geom["pump_teeth"]:
                    raise ValueError(f"Frequency count {geom['pump_teeth']} disagrees with adapter {teeth}")
                if usable(r) and r["visits"]*2*geom["pump_teeth"]<n*n:
                    raise ValueError("Insufficient independent pump settings for a dense real matrix")
                i=counts["evaluated"];counts["evaluated"]+=1
                ident=hashlib.sha256((provider+key).encode()).hexdigest()[:16]
                row=dict(trial=i,id=ident,dimension=n,provider=provider,config=c,result=r,spectrum=geom,
                         caps=matched,band_class=band,model_sha256=model_hash,search_seed=seed,elapsed_seconds=round(time.monotonic()-start,3))
                area=estimate_trial_area(r)
                if usable(r):
                    area.update(fixed_area_metrics(n*n, r["rate_gvec_s"], area["area_lower_bound_mm2"], area_complete=False))
                row["footprint"]=area
                logline(out,row)
                if usable(r):
                    group=(r["architecture"],matched[0],band,data.get("slope"),r["rate_gvec_s"],
                           data.get("hop_db",.2),data.get("input_headroom",r.get("signed_headroom",3.)),
                           area["area_basis"],area["area_status"])
                    score=parts_vector(r,area)
                    pool=front[group]
                    if not any(all(a<=b for a,b in zip(p[0],score)) for p in pool):
                        pool[:]=[p for p in pool if not all(a<=b for a,b in zip(score,p[0]))]
                        pool.append((score,c))
            except Exception as error:
                counts["errors"]+=1
                if counts["errors"]>=50 and counts["errors"]>counts["evaluated"]:
                    raise RuntimeError(f"Repeated evaluation errors in {worker}") from error
                logline(out,dict(provider=provider,dimension=n,config=locals().get("c"),error=repr(error)))
    report=dict(complete=True,worker=worker,wall_seconds=time.monotonic()-start,counts=dict(counts),
                rejected=dict(rejected),pareto_groups=len(front),unique_parameter_sets=len(seen))
    save_json(directory/"status.json",report)
    return report


def run(args):
    root=args.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    workers=args.workers
    jobs=[]
    try:
        for w in workers:
            command=[sys.executable,str(Path(__file__).resolve()),"--output",str(root),
                     "--worker",w,"--seconds",str(args.seconds),"--seed",str(args.seed),
                     "--caps",*map(str,args.caps)]
            jobs.append(subprocess.Popen(command))
        while not all((root/w/"status.json").is_file() for w in workers):
            if any(job.poll() is not None for job in jobs):
                raise RuntimeError("An optimizer worker exited during initialization")
            time.sleep(.05)
        start=time.monotonic()
        available=args.seconds
        if args.deadline_utc:
            end=datetime.fromisoformat(args.deadline_utc)
            available=end.timestamp()-time.time()
            if available<=0:
                raise ValueError("The synchronized search deadline has passed")
        status=dict(complete=False,started_utc=CLOCK(),monotonic_start=start,requested_seconds=args.seconds,
                    monotonic_deadline=start+available,scheduled_worker_seconds=available,
                    seed=args.seed,caps=sorted(set(args.caps)),workers=workers,minimum_pitch_ghz=12.5,
                    primary_pump_span_thz=6.5,extended_pump_span_thz=12.8,
                    area_reference_budgets_mm2=DEFAULT_AREA_BUDGETS_MM2,deadline_utc=args.deadline_utc)
        save_json(root/"status.json",status)
        for job in jobs:
            if job.wait():
                raise RuntimeError("An optimizer worker exited during the search")
        reports=[json.loads((root/w/"status.json").read_text()) for w in workers]
    finally:
        for job in jobs:
            if job.poll() is None:
                job.terminate()
                job.wait()
    status.update(complete=True,finished_utc=CLOCK(),wall_seconds=time.monotonic()-start,
                  worker_reports=reports)
    save_json(root/"status.json",status)
    print(json.dumps(status,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seconds",type=float,default=300.)
    ap.add_argument("--deadline-utc",help="Optional shared absolute deadline for parallel campaign jobs.")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--caps",type=int,nargs="+",default=list(CAPS))
    ap.add_argument("--seed",type=int,default=SEARCH_SEED)
    ap.add_argument("--workers",choices=WORKERS,nargs="+",default=list(WORKERS))
    ap.add_argument("--worker",choices=WORKERS,help=argparse.SUPPRESS)
    args=ap.parse_args()
    if not np.isfinite(args.seconds) or args.seconds<=0 or min(args.caps)<=0 or max(args.caps)>516 or len(set(args.workers))!=len(args.workers):
        ap.error("Use a positive finite duration, pump caps from 1 to 516, and distinct workers")
    if args.worker:
        worker_loop(args.worker,args.output,args.seed,args.seconds,tuple(sorted(set(args.caps))))
    else:
        run(args)
