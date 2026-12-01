"""Explore the two-DFG serial dot and optical address-tag accumulator.

First enumerate a shot-noise/energy proxy to choose a range of promising and
deliberately stressed configurations. Then propagate both independent matrices
with all three fields, native amplifier loading and sampled vacuum. Holdouts
change the matrices, the input stream and the passive interferometer errors.
"""

from argparse import ArgumentParser
from dataclasses import replace
import itertools
import json
from pathlib import Path
import time

import numpy as np

from tagged_dfg import AMP_EFF, DATA_RATIO, E0, Setting, run
from area import HERE, row_layout


def proxy(s):
    n,k=s.width,s.group
    r1,r2,t=s.write_angle,s.tag_angle,s.input_tap
    loss=10**(-s.loop_db/10)
    row=t*.5*r1**2*np.sinh(r2)**2*10**(-np.ceil(np.log2(n))*s.selector_db_per_level/10)
    fresh=1+(k-1)*(1-10**(-s.pump_return_db/10))
    p=(2*r1*r1+r2*r2)*fresh/(k*.008*s.slope*.25*n)*1000
    active=((n-1)/n*(1-loss*(1-t))+1/n)*s.brightness*E0*DATA_RATIO/AMP_EFF*1000
    gran=max(np.sinh(r2)**2, 1/loss-1)
    var=2*(1+n*gran)/(s.brightness*row)
    return dict(energy_proxy=p+active, rms_proxy=np.sqrt(var), gain_request_db=-10*np.log10(row))


def configs(n,k,count):
    rows=[]
    for r1,r2,t,b in itertools.product((.21,.28,.36,.48,.60,.78,1.0),
                                      (.18,.23,.29,.36,.45,.58,.76),
                                      (.18,.29,.42,.59,.73), (120000,240000,400000,650000,1_000_000,1_600_000)):
        s=Setting(width=n,group=k,groups=max(1,6//k),write_angle=r1,tag_angle=r2,
                  input_tap=t,brightness=b,margin_db=.16,calibrate_stage=False)
        pred=proxy(s)
        if pred["gain_request_db"]<29 and .035<pred["rms_proxy"]<.30:
            rows.append((s,pred))
    seen=set(); selected=[]
    for mu in (.055,.07,.085,.10,.12,.16):
        group=sorted(rows,key=lambda cell:cell[1]["energy_proxy"]*(1+abs(np.log(cell[1]["rms_proxy"]/mu))**2*20))
        for s,_ in group[:6]:
            if s not in seen: selected.append(s);seen.add(s)
    rg=np.random.default_rng(n+1733*k)
    rg.shuffle(rows)
    for s,_ in rows:
        if s not in seen: selected.append(s);seen.add(s)
        if len(selected)>=count:break
    return selected[:count]


def summarize(s):
    det=run(s)
    noisy=run(s,True)
    return dict(width=s.width,K=s.group,photons=s.brightness,tap=s.input_tap,
                write=s.write_angle,read=s.tag_angle,seed=s.matrix_seed,
                area=det["nominal_area_mm2"],fresh_or_reused="fresh" if s.group==1 else "same independently programmed W over this group",
                noisy_rms=noisy["measured_two_stage_relative_error"],mean_rms=det["measured_two_stage_relative_error"],
                gain=min(det["minimum_stage_projected_gain_db"]),energy=det["energy_fj_mac_per_stage"],
                pdeplete=[d["max_shaped_and_tag_depletion"] for d in det["stages"]],
                components=[d["rails_fj_mac"] for d in det["stages"]],**proxy(s))


def save_line(path,row):
    with path.open("a") as out:
        out.write(json.dumps(row,allow_nan=False)+"\n")


def sequential(count):
    order=[(64,1),(64,4),(64,8),(32,1),(32,4),(32,8),(128,1),(64,12)]
    cases={setting:configs(*setting,count) for setting in order}
    fname=HERE/"dfg-trials.jsonl"
    evaluated=set()
    if fname.is_file():
        for line in fname.read_text().splitlines():
            r=json.loads(line);evaluated.add((r["width"],r["K"],r["photons"],r["tap"],r["write"],r["read"]))
    for idx in range(count):
        for key in order:
            s=cases[key][idx]
            if (s.width,s.group,s.brightness,s.input_tap,s.write_angle,s.tag_angle) in evaluated:
                continue
            save_line(fname,summarize(s))


def holdout():
    records=[json.loads(line) for line in (HERE/"dfg-trials.jsonl").read_text().splitlines()]
    selected=[]
    for key in sorted({(r["width"],r["K"]) for r in records}):
        rows=[r for r in records if (r["width"],r["K"])==key]
        # Observed gains are often offset by operating point. In the holdout we
        # calibrate a scalar from different x rather than using test outputs.
        rows=sorted(rows,key=lambda r:max(r["energy"])*(1+max(0,r["noisy_rms"]/.09-1)*6+max(0,-r["gain"]-.5)*2))
        selected.extend(rows[:2])
    old=HERE/"dfg-validation.jsonl"; done=set()
    if old.is_file():
        done={(r["width"],r["K"],r["write"],r["read"],r["tap"],r["photons"],r["seed"])
              for r in map(json.loads,old.read_text().splitlines())}
    for seed,shape in ((51291,False),(37481,True),(12311,True)):
        for r in selected:
            s=Setting(width=r["width"],group=r["K"],groups=max(1,12//r["K"]),brightness=r["photons"],
                      write_angle=r["write"],tag_angle=r["read"],input_tap=r["tap"],matrix_seed=seed,
                      waveform_seed=seed*17,matter_seed=seed*5,margin_db=.20,calibrate_stage=True,
                      complex_probes=shape)
            unique=(s.width,s.group,s.write_angle,s.tag_angle,s.input_tap,s.brightness,s.matrix_seed)
            if unique in done: continue
            save_line(old,summarize(s)|dict(input_quadratures="complex" if shape else "signed real"))
            done.add(unique)


if __name__=="__main__":
    p=ArgumentParser(description=__doc__);p.add_argument("--count",type=int,default=28);p.add_argument("--holdout",action="store_true")
    a=p.parse_args()
    if a.holdout: holdout()
    else: sequential(a.count)
