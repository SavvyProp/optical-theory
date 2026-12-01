"""Run the multiobjective optical MVM search and independent validation from one command."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from optimize_mvm import save_json, scalar
from multiplier_area import matrix_capacity_by_budget
from refinement_shortlist import select
from refinement_stress import challenge
from summarize_mvm import plot, summarize
from verify_mvm import FINAL_SEED, choose, fingerprint, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds",type=float,default=3600.,help="wall-clock optimization budget per parallel worker")
    parser.add_argument("--output",required=True,type=Path,help="new results directory")
    parser.add_argument("--eight-rail-energy",action="store_true",
                        help="optimize the selected 1024 × 1024 MVM with the two-stage material and electrical replay")
    parser.add_argument("--pump-boundary",choices=("on_chip","electrical"),
                        help="pump reference plane for the eight-rail energy search")
    parser.add_argument("--seed",type=int,default=44603)
    parser.add_argument("--audit-seed",type=int,default=FINAL_SEED)
    parser.add_argument("--second-audit-seed",type=int,default=5631941)
    parser.add_argument("--plot",action="store_true",help="also render the comparison figure using Matplotlib")
    parser.add_argument("--audit-limit",type=int,default=0,help="maximum promoted configurations; 0 audits the whole shortlist")
    args = parser.parse_args()
    if args.seconds<=0 or args.audit_limit<0 or len({args.seed,args.audit_seed,args.second_audit_seed})!=3:
        parser.error("Use positive duration, nonnegative audit limit, and distinct optimization and audit seeds.")
    root = args.output.resolve()
    if args.pump_boundary and not args.eight_rail_energy:
        parser.error("--pump-boundary applies to --eight-rail-energy")
    if args.eight_rail_energy:
        campaign = Path(__file__).resolve().parents[2] / "eight-rail-energy-3h" / "campaign.py"
        subprocess.run([sys.executable, str(campaign), "--seconds", str(args.seconds),
                        "--seed", str(args.seed), "--output", str(root),
                        *(["--pump-boundary",args.pump_boundary] if args.pump_boundary else []),
                        "--compare-error-ports", "--prior-controls"], check=True)
        return
    root.mkdir(parents=True,exist_ok=False)
    here = Path(__file__).resolve().parent
    env = dict(os.environ,PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    primary = root/"exploration"
    stress = root/"refinement"
    commands = [
        [sys.executable,str(here/"optimize_mvm.py"),"--seconds",str(args.seconds),
         "--output",str(primary),"--seed",str(args.seed)],
        [sys.executable,str(here/"refine_mvm.py"),"--seconds",str(args.seconds),
         "--output",str(stress),"--main-fronts",str(primary/"search-fronts.json"),
         "--seed",str(args.seed+1)],
        [sys.executable, str(here/"spatial_wdm_search.py"), "--modes", "1", "2", "4", "8",
         "--teeth", "8", "16", "32", "64", "--parallel-guides", "1", "2",
         "--seed", str(args.seed), "--if-absent", "--output", str(root/"spatial-wdm.json")],
    ]
    processes = []
    try:
        for command in commands:
            processes.append(subprocess.Popen(command,env=env))
        for process in processes:
            if process.wait()!=0:
                raise RuntimeError(f"Search worker failed: {process.args[1]}")
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
    nominated = {row["id"]:row for row in choose([primary/"trials.jsonl",stress/"trials.jsonl"])}
    stress_front = json.loads((stress/"fronts.json").read_text())
    for row in select(stress_front["rows"])["rows"]:
        key = fingerprint(row)
        item = nominated.setdefault(key,dict(id=key,provider=row["provider"],config=row["config"],
                                              screen=row["result"],categories=[]))
        item["categories"].extend([[criterion] for criterion in row["selected_for"]])
    finalists = list(nominated.values())
    save_json(root/"finalists.json",finalists)
    paths = [root/"validation.jsonl",root/"blind.jsonl"]
    structured = root/"structured.jsonl"
    def append(stream, value):
        stream.write(json.dumps(value,default=scalar,allow_nan=False,separators=(",",":"))+"\n")
    with paths[0].open("x",buffering=1) as a, paths[1].open("x",buffering=1) as b, \
         structured.open("x",buffering=1) as s, (root/"rejections.jsonl").open("x",buffering=1) as failures:
        for row in finalists[:args.audit_limit or None]:
            try:
                for stream,seed in ((a,args.audit_seed),(b,args.second_audit_seed)):
                    append(stream,verify(row,seed))
                    tests = challenge(row["provider"],row["config"],seed)
                    append(s,dict(id=row["id"],seed=seed,stress=tests))
            except (ArithmeticError,AssertionError) as error:
                append(failures,dict(id=row["id"],provider=row["provider"],config=row["config"],error=repr(error)))
    table = summarize(paths,structured)
    spatial = json.loads((root/"spatial-wdm.json").read_text())
    capacity = matrix_capacity_by_budget(
        dict(width=row["native_width"], candidate_id=row["id"], architecture=row["architecture"],
             area_mm2=row["area_mm2"] if row["area_complete"] else row["area_lower_bound_mm2"],
             area_complete=row["area_complete"], rate_gvec_s=row["rate_gvec_s"],
             energy_fj_mac=row["energy_fj_mac"], rms=row["worst_dense_panel"], weight_reuse=row["weight_reuse"])
        for row in table)
    save_json(root/"matrix-capacity.json", dict(
        spatial_wdm_ideal_cascade=spatial["largest_native_matrix_by_area"],
        independent_single_stage_panels=capacity,
        scope="Largest native dense matrix among sampled operating points. Compare rate and precision for each winner."))
    if table:
        with (root/"verified-designs.csv").open("w",newline="") as out:
            writer = csv.DictWriter(out,fieldnames=table[0])
            writer.writeheader()
            writer.writerows(table)
        if args.plot:
            plot(table,root/"energy-precision.png")
    print(f"Designs verified on both independent propagation panels in {root}: {len(table)}")
    print(f"Largest native matrix by area and evidence class: {root/'matrix-capacity.json'}")
    print(f"Native spatial-WDM compiler, schedule and density screens: {root/'spatial-wdm.json'}")


if __name__=="__main__":
    main()
