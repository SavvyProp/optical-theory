"""Mutate complete measured circuits selected at several energy/area/precision tradeoffs."""
from copy import deepcopy
import json
from pathlib import Path
import random
import subprocess
import sys
import time

from area import occupied

HERE=Path(__file__).resolve().parent
RUN=HERE/"frontier"


def pool(m):
    rows=[]
    for directory in (HERE/"replay/results",HERE/"joint/results",RUN/"results"):
        for p in directory.glob("*.json"):
            if p.name.endswith(".progress.json"):
                continue
            r=json.loads(p.read_text())
            s=r["spec"]
            h=r["archive_settings"]
            if (s["m"]==m and s.get("challenge","dense")=="dense" and h["brightness"]==500000
                    and h["source_return"]==1.7 and h["material"]=="reference_low_loss_fig2_gvd"
                    and s["output"].get("router")=="natural" and not s.get("active_input")):
                rows.append((p,r,occupied(r,"low")["area_mm2"]))
    return rows


def propose(counter):
    m=(64,32)[counter%2]
    rng=random.Random(495720+counter)
    area_cost=(0,.04,.10,.18)[(counter//2)%4]
    two_bound=(.20,.225,.245)[(counter//4)%3]
    def score(item):
        _,r,mm2=item
        return (r["mean_total_fj"]+area_cost*mm2+80*max(0.,r["two_stage_rms"]-two_bound)
                +100*max(0.,r["one_stage_rms"]-min(.18,two_bound*.73))
                +8*max(0.,-.12-r["worst_local_gain_db"]))
    candidates=sorted(pool(m),key=score)
    src,r,_=rng.choice(candidates[:4])
    s=deepcopy(r["spec"])
    s.pop("input_prefilter",None)
    s.pop("output_prefilter",None)
    s.update(name=f"f{counter:03d}-m{m}",seed=574811,calls=3,challenge="dense")
    h=s["system"]
    h.update(nodes=12,chunksize=11)
    changes=rng.sample(["gain","guide","schedule","input","route","input","timing"],rng.choice([2,3,4]))
    if "guide" in changes:
        h.update(length=rng.choice([6.,7.,8.,8.5,9.,9.5,10.25,11.]),
                 matrix_coupler=rng.choice([.68,.71,.74,.78]))
    if "gain" in changes:
        h.update(gain=rng.choice([40.,41.,42.,42.5,43.]),front=rng.choice([9.,9.75,10.,10.5,11.]),
                 output_amp_length=rng.choice([4.5,4.8,5.,5.3]),gate_length=rng.choice([3.,3.5,4.5]))
    if "input" in changes:
        fam=rng.choice(["variable","fiber_arms","fiber_tree","tree","variable"])
        s["input"]={"family":fam}
        if fam=="variable":
            s["input"].update(burst=rng.choice([2,4,8]),electrode_mm=rng.choice([4.5,6.,9.]))
        if fam.startswith("fiber"):
            s["input"]["fiber_interface_db"]=.75
            if fam=="fiber_arms": s["input"]["fiber_levels"]=rng.choice([1,2])
    if "schedule" in changes:
        s["schedule"]=dict(offset_stride=rng.choice([1,2,4,8]),fiber_levels=rng.choice([0,0,1,2]))
    if "route" in changes:
        s["mirror"]=rng.choice([False,True,True])
        s["mirror_band"]=rng.choice(["lower","upper","alternating"])
    if "timing" in changes:
        duration=rng.choice([2.,2.5,3.] if m==64 else [2.,2.25,2.5,2.75])
        h.update(hold=duration,release_start=duration/2+(1-m/128)/2+rng.choice([0.,.03125,-.03125]),
                 slot_ps=rng.choice([112.,120.,128.,144.,160.]))
    s["input_dispersion"]={}
    return s,dict(parent=str(src.relative_to(HERE)),component_area_weight=area_cost,
                  two_stage_selection_rms=two_bound,mutation=changes)


def main():
    for folder in ("results","settings","logs"):
        (RUN/folder).mkdir(parents=True,exist_ok=True)
    ledger=RUN/"trials.jsonl"
    counter=len(ledger.read_text().splitlines()) if ledger.exists() else 0
    while not json.loads((HERE/"guide-progress.json").read_text())["complete"]:
        s,decision=propose(counter)
        name=s["name"]
        cfg=RUN/"settings"/(name+".json")
        cfg.write_text(json.dumps(s,indent=1)+"\n")
        out=RUN/"results"/cfg.name
        decision.update(name=name,start=time.time())
        with (RUN/"logs"/(name+".log")).open("w") as log:
            p=subprocess.run([sys.executable,"-B",str(HERE/"system_replay.py"),str(cfg),str(out),"--workers","1"],
                             stdout=log,stderr=subprocess.STDOUT)
        decision.update(finish=time.time(),exit_code=p.returncode)
        with ledger.open("a") as f:
            f.write(json.dumps(decision)+"\n")
        counter+=1


if __name__=="__main__":
    main()
