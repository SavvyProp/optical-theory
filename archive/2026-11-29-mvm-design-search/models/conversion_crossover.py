"""Find the useful per-joule conversion slope each selected circuit needs at a fixed energy."""
import argparse
import itertools
import json
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

import search_hankel
import search_rows
from optimize_mvm import scalar
from optimization_workload import dense_case


def templates():
    for rows,sections,encoding in [(8,4,"iq"),(4,8,"real"),(4,8,"iq"),(2,16,"iq")]:
        yield "search_rows",dict(encoding=encoding,rows=rows,group=128,rate=1.,topology="ring",
                                 stations=sections,calibration="depth",clip=3.)
    for n,carry,lock in [(64,16,"passive"),(64,32,"pilot"),(128,16,"pilot")]:
        yield "search_hankel",dict(kind="masked",width=n,carry=carry,reuse=32,stages=8,
                                  rate=1.,signs="golay",output_signs="golay",clip=3.,lock=lock,
                                  cyclic=n==128)


def price(provider,c,seed):
    if provider=="search_rows":
        _,_,_,b,_ = search_rows.ledger(c)
        return b.total+search_rows.ROUTE_PJ*1000/128**2
    s = search_hankel.mask_schedule(c)
    norm = 2*s["strips"]*s["guard_ratio"]*np.mean(1/(s["path_transmission"]*s["idler_suffix"]))
    b = search_hankel.masked_sources(c,s,norm)
    ratios = []
    for i in range(3):
        w,_ = dense_case(seed,i,1)
        p = search_hankel._program_for(w,c["width"],c,s)[0]
        ratios.append(search_hankel._weighted_pumps(p,s)/norm)
    rails = b["rails_pj"].copy()
    rails["pump"] *= max(ratios)
    return sum(rails.values())*1000/128**2


def optimize(path,target,seed,slopes=None):
    completed = set()
    if path.exists():
        completed = {row["job"] for row in map(json.loads,path.read_text().splitlines())}
    with path.open("a",buffering=1) as out:
        # Cycle through architectures early, then refine read precision and
        # the pump/input power balance. Every root uses the same pump program.
        grid = itertools.product((.08,.09,.07,.095,.085,.075),(.75,1.,.55,1.25),
                                 (3.,sqrt(3)),templates(),slopes or [None])
        for job,(read,balance,launch,(provider,base),fixed_slope) in enumerate(grid):
            if job in completed:
                continue
            c = dict(base,read_rms=read,input_headroom=launch)
            c["power_scale" if provider=="search_rows" else "pump_scale"] = balance
            def cost(slope):
                return price(provider,dict(c,slope=slope),seed)-target
            if fixed_slope is None and cost(16)>0:
                out.write(json.dumps(dict(job=job,provider=provider,config=c,reason="above target through 16x"))+"\n")
                continue
            c["slope"] = brentq(cost,.02,16.) if fixed_slope is None else fixed_slope
            r = (search_rows.score(c,seed,2,5,False) if provider=="search_rows"
                 else search_hankel.evaluate(c,seed))
            out.write(json.dumps(dict(job=job,provider=provider,config=c,target=target,seed=seed,result=r),
                                 separators=(",",":"),default=scalar,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--target",type=float,default=9.9)
    parser.add_argument("--seed",type=int,default=77821)
    parser.add_argument("--slopes",nargs="+",type=float,help="sweep these per-joule slopes instead of solving an energy crossing")
    args = parser.parse_args()
    optimize(args.output,args.target,args.seed,args.slopes)
