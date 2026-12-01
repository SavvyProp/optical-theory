"""Timed, restartable search on physical dot sections with periodic comb controls."""
import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

from bus import Config, HERE, simulate


def utc():
    return datetime.now(timezone.utc).isoformat()


def architecture(c):
    return (c.length_mm,c.rows,c.depth,c.gain_db,c.mid_loss_db,c.input_excess_db,c.output_excess_db,
            c.filter_er_db,c.material,c.calibration_scale)


def propose(rng, idx, history):
    default=Config(nodes=44,calls=4,groups=5,seed=1002881)
    if idx < 12:
        return replace(default,rows=(1,2,4)[idx%3],gain_db=(37,40,43,45)[idx//3]),"common-matrix baseline"
    short=sorted([h for h in history if h["config"]["challenge"]=="dense" and h["output_relative_field_rms"]<.18],
                 key=lambda h:h["supplied_weight_fj_mac"] + 25*h["output_relative_field_rms"]+
                     25*max(0,-h["min_vector_gain_db"]-.1)+15*max(0,h["output_field_gain_db"]-.2))
    if idx%9 in (0,1,2) and short:
        best=short[rng.randrange(min(12,len(short)))]
        c=Config(**best["config"])
        if idx%9==0:
            return replace(c,seed=rng.randrange(2**20),groups=8,noise=False,challenge="dense"),"new-matrix repeat"
        if idx%9==1:
            return replace(c,seed=rng.randrange(2**20),groups=8,noise=True),"quantum-noise probe"
        return replace(c,seed=rng.randrange(2**20),groups=5,noise=False,challenge=rng.choice(["aligned","cancel","focus"])),"structured stress"
    c=default
    if rng.random()<.55 and short:
        c=Config(**rng.choice(short[:min(25,len(short))])["config"])
    updates={}
    choices=dict(length_mm=(5.,7.,8.,9.,10.,11.,12.,14.),rows=(1,2,4),
                 depth=(2,4,8),gain_db=(35.,37.,38.,39.,40.,41.,42.,43.,44.,45.,46.),
                 filter_er_db=(18.,24.,30.,36.,44.),mid_loss_db=(.1,.15,.25,.4,.65),
                 input_excess_db=(0.,.35,.75),output_excess_db=(0.,.25,.5,1.),
                 calibration_scale=(.9,.925,.95,.975,1.))
    keys=list(choices)
    for key in rng.sample(keys,rng.randrange(2,8)):
        updates[key]=rng.choice(choices[key])
    updates.update(challenge="dense",noise=False,nodes=44,groups=5,calls=4,seed=1002881,
                   material="reference_low_loss_fig2_gvd")
    if idx%14==0:
        updates["material"]="reference_moderate_loss_fig2_gvd"
    if idx%41==0:
        updates["material"]="narrow_ridge_model"
    if idx%47==0:
        updates["length_mm"]=rng.choice((7.,10.))
        updates["material"]="kumar_measured_loss_fig2_gvd"
    return replace(c,**updates),"adaptive mutation or exploration"


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--until",required=True)
    ap.add_argument("--output",type=Path,default=HERE/"trials.jsonl")
    args=ap.parse_args()
    deadline=datetime.fromisoformat(args.until).timestamp()
    existing=[json.loads(x) for x in args.output.read_text().splitlines()] if args.output.exists() else []
    seen={json.dumps(x["config"],sort_keys=True) for x in existing}
    ok=[x for x in existing if "supplied_weight_fj_mac" in x]
    n=len(existing)
    while time.time()<deadline:
        rng=random.Random(7700291+n)
        c,method=propose(rng,n,ok)
        count=0
        while json.dumps(asdict(c),sort_keys=True) in seen:
            if count==12:
                c=replace(c,seed=rng.randrange(2**30))
            else:
                c,method=propose(rng,n+count+1,ok)
            count+=1
        key=json.dumps(asdict(c),sort_keys=True)
        start=utc()
        try:
            with __import__("numpy").errstate(invalid="raise",over="raise",divide="raise"):
                row=simulate(c)
                json.dumps(row,allow_nan=False)
        except (ValueError,FloatingPointError,OverflowError,ArithmeticError) as exc:
            row=dict(config=asdict(c),rejected=str(exc))
        row.update(id=n,method=method,start_utc=start,end_utc=utc())
        with args.output.open("a") as f:
            f.write(json.dumps(row,allow_nan=False)+"\n")
        seen.add(key)
        if "rejected" not in row:ok.append(row)
        if n%50==0:print(n,row.get("supplied_weight_fj_mac"),row.get("output_relative_field_rms"),flush=True)
        n+=1


if __name__ == "__main__":
    main()
