"""Test the two-real-row, one-idler SFG receiver against a running capacity search deadline."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import capacity_stripes
import search_rows
from optimize_mvm import save_json
from run_tooth_budget import logline
from tooth_budget import eligibility, spectrum


def run(root):
    state = json.loads((root/"status.json").read_text())
    start = state["monotonic_start"]
    deadline = start+state["requested_seconds"]
    seed = state["seed"]
    begin = time.monotonic()
    if begin >= deadline:
        raise ValueError("The common optimization clock has finished.")
    directory = root/"split-polish"
    directory.mkdir(exist_ok=True)
    order = [(256,128), (256,256), (128,128)]
    rng = np.random.default_rng(seed+433)
    previous = directory/"trials.jsonl"
    history = []
    if previous.exists():
        with previous.open() as saved:
            history = [json.loads(line) for line in saved]
    used = {row["id"] for row in history}
    families = Counter(str((row["dimension"],row["caps"][0])) for row in history)
    warm = set(order)
    best = {}
    save_json(directory/"status.json",{"ready":True,"complete":False})
    with (directory/"trials.jsonl").open("a",buffering=1) as out:
        while time.monotonic() < deadline:
            n,limit = order[len(used)%len(order)]
            stripes = n > limit
            provider = "capacity_stripes" if stripes else "search_rows"
            model = capacity_stripes if stripes else search_rows
            key = n,limit
            if key in warm:
                warm.remove(key)
                group=n//4
                c=dict(dimension=n,data_pitch_ghz=6400./n,encoding="iq",rows=2,group=group,
                       rate=1.,topology="ring",stations=group//8,input_headroom=np.sqrt(3.),
                       read_rms=.082,power_scale=1.,slope=4.,projection="single",calibration="depth",
                       clip=3.,hop_db=.2)
                if stripes:
                    c["columns"]=limit
            elif key not in best or rng.random()<.4:
                group = int(rng.choice([n//8,n//4,n//2]))
                stations = group // int(rng.choice([2,4,8]))
                c = dict(dimension=n,data_pitch_ghz=6400./n,encoding="iq",rows=2,group=group,
                         rate=1.,topology="straight" if stations==group//2 else "ring",stations=stations,
                         input_headroom=np.sqrt(3.),read_rms=float(rng.choice([.08,.085,.09,.095])),
                         power_scale=float(rng.choice([.8,1.,1.25])), slope=float(rng.choice([1.,4.,4.])),
                         projection="single",calibration="depth",clip=3.,hop_db=.2)
                if stripes:
                    c["columns"]=limit
            else:
                c = dict(best[key][1])
                axis = str(rng.choice(["read_rms","slope","power_scale","hop_db","group"]))
                if axis=="group":
                    c["group"] = int(rng.choice([n//8,n//4,n//2]))
                    c["stations"] = c["group"]//int(rng.choice([2,4,8]))
                    c["topology"]="straight" if c["stations"]==c["group"]//2 else "ring"
                else:
                    vals = dict(read_rms=[.065,.07,.075,.08,.085,.09,.095,.10],
                                slope=[1.,4.],power_scale=[.4,.63,.8,1.,1.25,1.6],hop_db=[.2,.5])
                    c[axis]=float(rng.choice(vals[axis]))
            spelling = json.dumps(c,sort_keys=True)
            ident = hashlib.sha256((provider+spelling).encode()).hexdigest()[:16]
            if ident in used:
                continue
            geom=spectrum(provider,c,n)
            caps,band=eligibility(geom)
            assert caps and geom["source_teeth"]==limit
            if not search_rows.timing(2,c["group"],c["stations"],c["topology"],1.,
                                      1000/c["data_pitch_ghz"],n):
                continue
            result=model.evaluate(c,seed)
            assert result["pump_teeth"]==limit and result["visits"]*result["macs_per_visit"]==n*n
            row=dict(trial=len(used),id=ident,dimension=n,provider=provider,config=c,result=result,
                     spectrum=geom,caps=caps,band_class=band,search_seed=seed,
                     model_sha256=hashlib.sha256(Path(model.__file__).read_bytes()).hexdigest(),
                     elapsed_seconds=round(time.monotonic()-start,3))
            logline(out,row)
            used.add(ident)
            families[str(key)]+=1
            score=result["energy_fj_mac"]*(1+30*max(0.,result["rms"]-.095))
            if score < best.get(key,(float("inf"),))[0]:
                best[key]=score,c
    save_json(directory/"status.json",dict(complete=True,worker="split-polish",counts={"evaluated":len(used)},
                                          by_family=dict(families),wall_seconds=time.monotonic()-begin,
                                          common_clock_end=time.monotonic()-start))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    run(parser.parse_args().root)
