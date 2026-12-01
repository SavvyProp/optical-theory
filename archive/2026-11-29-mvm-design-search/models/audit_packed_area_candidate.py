"""Transfer a selected two-band design between direct masks and a resident pump bank."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path

from optimize_mvm import scalar, save_json
from packed_area_search import Design, probe


def audit(args):
    root=args.directory
    with (root/"trials.jsonl").open() as stream:
        trained=next(row for row in map(json.loads,stream) if row["id"]==args.id and row["kind"]=="search")
    base=Design(**trained["config"])
    cases=[]
    # Same size, schedule, native output and independent matrix panels under
    # each delivery choice. Hold 64 resident columns with one refill at 32.
    for seed in args.seeds:
        for resident,loss in ((False,.1),(True,.1),(True,.3),(True,.8)):
            c=replace(base,resident=resident,weight_loss_db=loss)
            cases.append((c,seed,64,"independent_matrix_panel",None))
            if not resident or loss==.1:
                cases.append((c,seed,4,"fresh_matrix_panel",None))
        for p in ("complex_iq","cancel_one_output","one_hot"):
            cases.append((replace(base,resident=True,weight_loss_db=.1),seed,32,"structured",p))
    # A comparator at the archive's measured slope and an electrical margin
    # control are tested on the same independently selected seed.
    for c in (replace(base,slope=1.),replace(base,resident=True,weight_loss_db=.1,slope=1.),
              replace(base,resident=True,weight_loss_db=.1,margin_db=.15)):
        cases.append((c,args.seeds[0],32,"independent_matrix_panel",None))
    if args.brightness_challenge:
        cases=[(replace(base,photons=b),args.seeds[0],max(32,base.width//2),kind,profile)
               for b in (base.photons,400000,1600000,6400000)
               for kind,profile in (("independent_matrix_panel",None),("structured","one_hot"))]
    elif args.matrix_challenge:
        cases=[(base,seed,32,"matrix_stress","complex_iq" if matrix=="complex" else None,matrix)
               for seed in args.seeds for matrix in ("dense","complex","orthogonal","correlated")]
    elif args.scale_challenge:
        cases=[(base,seed,32,"matrix_stress",None,matrix)
               for seed in args.seeds for matrix in ("correlated","dense_contractive","correlated_contractive")]
    path=root/args.filename
    completed=set()
    if args.resume and path.exists():
        with path.open() as stream:
            for row in map(json.loads,stream):
                if row["tuned_parent_id"]!=args.id:raise ValueError("The saved panel used a different selected design")
                completed.add((Design(**row["config"]),row["seed"],row["calls"],row["kind"],
                               row.get("heldout_probe_profile"),row.get("matrix_profile","dense")))
    remaining=[job for job in cases if (tuple(job) if len(job)==6 else (*job,"dense")) not in completed]
    with path.open("a" if args.resume else "x",buffering=1) as out,ProcessPoolExecutor(args.workers) as pool:
        pending={pool.submit(probe,*job):job for job in remaining}
        for future in as_completed(pending):
            try:
                row=future.result()
            except (ArithmeticError,AssertionError,ValueError) as error:
                if not args.brightness_challenge:
                    raise
                d,s,calls,kind,pr=pending[future]
                row=dict(kind="rejected",test_kind=kind,heldout_probe_profile=pr,config=vars(d),seed=s,error=repr(error))
            row["tuned_parent_id"]=args.id
            out.write(json.dumps(row,default=scalar,separators=(",",":"),allow_nan=False)+"\n")
    save_json(root/(args.filename+".status.json"),dict(complete=True,tests=len(cases),
        selected_on_search_seed=trained["seed"],independent_test_seeds=args.seeds))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path);p.add_argument("id");p.add_argument("--filename",default="matched-delivery.jsonl")
    p.add_argument("--seeds",nargs="+",type=int,default=[88093,614777])
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--resume",action="store_true",help="Continue an interrupted test panel from its completed rows.")
    p.add_argument("--brightness-challenge",action="store_true",help="Probe whether brightness rescues sparse accuracy at the same amplifier area and saturation cap.")
    p.add_argument("--matrix-challenge",action="store_true",help="Check new real, complex, orthogonal and correlated matrix pairs at the selected physical settings.")
    p.add_argument("--scale-challenge",action="store_true",help="Compare correlated and spectrally rescaled matrices under fixed native field units.")
    audit(p.parse_args())
