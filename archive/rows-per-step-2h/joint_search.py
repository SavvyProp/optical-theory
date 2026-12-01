"""Adaptive loaded two-layer trials, alternating both practical guide budgets."""
from copy import deepcopy
import json
from pathlib import Path
import random
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
RUN = HERE / "joint"
SEED = 112654


def base(m):
    return dict(m=m, seed=SEED, calls=3, challenge="dense",
        system=dict(nodes=10, chunksize=11, hold=2., release_start=1.25 if m==64 else 1.375,
                    length=9., slot_ps=180., matrix_coupler=.71),
        input=dict(family="tree"),
        output=dict(mode="interleaver",shifter="ramp",anchor_offset=0 if m==64 else 1,
                    electrode_mm=9.,router_length_mm=6.))


def propose(rng, m, prior, instructions):
    done = {row["proposal"] for row in prior if row["m"] == m}
    for rule in instructions:
        if rule["m"] == m and rule["label"] not in done:
            spec = base(m)
            for field, values in rule["changes"].items():
                if isinstance(values,dict):
                    spec.setdefault(field,{}).update(values)
                else:
                    spec[field]=values
            return spec, rule["label"]
    def penalty(row):
        return (row["energy"] + 65*max(0.,row["rms1"]-.16)
                + 55*max(0.,row["rms2"]-.22) + 6*max(0.,-.10-row["gain"]))
    candidates = [row for row in prior if row["m"]==m and "energy" in row]
    if candidates and rng.random()<.78:
        pool = sorted(candidates,key=penalty)[:6]
        spec = json.loads((RUN/"settings"/(rng.choice(pool)["name"]+".json")).read_text())
    else:
        spec = base(m)
    system, ip, op = spec["system"],spec["input"],spec["output"]
    groups = rng.sample(["replay","aperture","matrix","gain","drive","slot"],rng.randint(1,4))
    for group in groups:
        if group=="replay":
            family = rng.choice(["tree","variable","variable","fixed","fiber_arms","fiber_tree"])
            ip.clear()
            ip["family"] = family
            if family in ("variable","fixed"):
                ip.update(burst=rng.choice([1,2,4,8]),electrode_mm=rng.choice([3.,4.5,6.,9.]))
            if family.startswith("fiber"):
                ip["fiber_interface_db"] = .75
                if family=="fiber_arms":
                    ip["fiber_levels"]=rng.choice([1,2])
        if group=="aperture":
            h = rng.choice([1.75,1.875,2.,2.125,2.25,2.5])
            system.update(hold=h,release_start=h/2+(1-m/128)/2+rng.choice([-.0625,0.,.0625]))
        if group=="matrix":
            system.update(length=rng.choice([8.,9.,9.5,10.,10.25,10.5,11.,12.]),
                          matrix_coupler=rng.choice([.62,.68,.71,.75,.8]))
        if group=="gain":
            system.update(gain=rng.choice([38.5,39.,40.,40.5,41.,42.]),
                          front=rng.choice([8.5,9.5,10.5,11.5]),
                          output_extra_db=rng.choice([.22,.35,.48,.6]))
        if group=="drive":
            op.update(electrode_mm=rng.choice([6.,9.,12.,15.,18.]),
                      router_length_mm=rng.choice([6.,9.,12.,15.]),
                      ramp_width_words=rng.choice([1.85,2.05,2.25]),
                      anchor_offset=rng.choice([0,1]) if m==64 else rng.choice([1,2]))
        if group=="slot":
            system["slot_ps"] = rng.choice([152.,160.,168.,180.,192.,200.])
    if op.get("router")=="natural":
        fold=128//m
        old=system["hold"]
        system["hold"]=max(1.,round(old*fold)/fold)
        system["release_start"] += (system["hold"]-old)/2
    return spec, "adaptive-"+"/".join(groups)


def main():
    for sub in ("settings","results","logs"):
        (RUN/sub).mkdir(parents=True,exist_ok=True)
    ledger=RUN/"trials.jsonl"
    prior=[json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    while not json.loads((HERE/"guide-progress.json").read_text())["complete"]:
        i=len(prior)
        rng=random.Random(498833+i)
        m=(64,32)[i%2]
        rules=json.loads((RUN/"proposals.json").read_text())
        spec,label=propose(rng,m,prior,rules)
        name=f"{i:04d}-m{m}"
        spec["name"]=name
        cfg=RUN/"settings"/(name+".json")
        cfg.write_text(json.dumps(spec,indent=1)+"\n")
        dest=RUN/"results"/(name+".json")
        start=time.time()
        with (RUN/"logs"/(name+".log")).open("w") as log:
            code=subprocess.run([sys.executable,"-B",str(HERE/"system_replay.py"),str(cfg),
                                 str(dest),"--workers","2"],stdout=log,stderr=subprocess.STDOUT).returncode
        result=dict(name=name,m=m,proposal=label,start=start,finish=time.time(),exit_code=code)
        if code==0:
            r=json.loads(dest.read_text())
            result.update(energy=r["mean_total_fj"],rms1=r["one_stage_rms"],rms2=r["two_stage_rms"],
                          gain=r["worst_local_gain_db"])
        prior.append(result)
        with ledger.open("a") as f:
            f.write(json.dumps(result)+"\n")
        if code:
            # Retry other settings, retaining the worker error and configuration.
            time.sleep(2)


if __name__=="__main__":
    main()
