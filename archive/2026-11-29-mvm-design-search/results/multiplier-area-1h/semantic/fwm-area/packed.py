"""Packed row and tag tests, frequency crosstalk, fresh/held pricing and independent holdouts."""

from dataclasses import asdict, replace
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from tagged_dfg import Setting, run, select_difference, tt, ff, normalized
from area import HERE, selector_stride


def weak_basis(n,m,sf,phase_rms=0.,grid=4):
    stride=selector_stride(n,sf);nt=stride*m*grid
    s=Setting(width=n,packed_rows=m,stride_factor=sf,samples_per_tooth=grid)
    rng=np.random.default_rng(7321+n*m)
    W=normalized(rng.standard_normal((n,n))+1j*rng.standard_normal((n,n)))
    # Two independent complex W matrices and the full signed & imaginary basis.
    X=np.zeros((2*n,nt),complex);X[:n,:n]=np.eye(n);X[n:,:n]=1j*np.eye(n)
    current=X.copy(); target=X[:,:n].copy()
    raw_fraction=0.
    for w in (W,normalized(rng.standard_normal((n,n))+1j*rng.standard_normal((n,n)))):
        phases=rng.normal(0,phase_rms,int(np.log2(stride)))
        cfg=replace(s,selector_db_per_level=0.)
        acc=np.zeros((len(X),nt),complex)
        for j in range(0,n,m):
            p=np.zeros(nt,complex);tag=np.zeros(nt,complex)
            for l in range(m):
                p[l*stride:l*stride+n]=w[j+l].conj();tag[l*stride+j+l]=1
            idler=tt(p)*tt(current).conj()
            # The filter sees two explicit adjacent periods, and a 40 ps
            # nominal envelope is physically extracted from its second period.
            selected=select_difference(np.stack((idler,idler),axis=1),cfg,rng,False,phases)
            out=ff(tt(tag)*selected.conj())
            acc+=out
        raw_fraction=max(raw_fraction,float(np.sum(abs(acc[:,n:])**2)/np.sum(abs(acc)**2)))
        acc[:,n:]=0
        current=acc;target=target@w.T
    return dict(width=n,simultaneous_rows=m,frequency_stride=stride,joint_source_addresses=n*m,
                union_span_THz=((m-1)*stride+n-1)*.025,phase_rms_rad=phase_rms,
                basis_vectors_each_stage=2*n,full_complex_cascade_rel=float(np.linalg.norm(current[:,:n]-target)/np.linalg.norm(target)),
                unfiltered_final_non_native_power_fraction=raw_fraction,
                note="Raw cross-products between different row groups are outside the native band. A physical edge filter remains necessary.")


def getrow(s):
    d=run(s,False);y=run(s,True)
    return dict(config=asdict(s),area=d["nominal_area_mm2"],energy=d["energy_fj_mac_per_stage"],
                gain=min(d["minimum_stage_projected_gain_db"]),noisy_rms=y["measured_two_stage_relative_error"],
                mean_rms=d["measured_two_stage_relative_error"],rails=[z["rails_fj_mac"] for z in d["stages"]],
                raw_nonnative_at_release=max(z["max_raw_outside_native_power_at_handoff"] for z in d["stages"]),
                raw_nonnative_inside=max(z["max_raw_outside_native_power_per_visit"] for z in d["stages"]),
                source_teeth=d["optical_mask_addresses_including_address_tags"],source_span_THz=d["shape_and_tag_span_THz"],
                visits=d["guided_visits_per_guide"])


def append(path,row):
    with path.open("a") as f:
        f.write(json.dumps(row,allow_nan=False)+"\n")


def explore(count):
    file=HERE/"packed-trials.jsonl"
    old=[json.loads(l) for l in file.read_text().splitlines()] if file.is_file() else []
    seeds={(r["config"]["width"],r["config"]["packed_rows"],r["config"]["group"],r["config"]["write_angle"],
            r["config"]["tag_angle"],r["config"]["input_tap"],r["config"]["brightness"],r["config"]["stride_factor"]) for r in old}
    rng=np.random.default_rng(18853)
    shapes=[(64,4,1),(64,4,4),(64,4,8),(64,4,12),(64,2,4),(32,4,4),(128,2,4),(64,2,1)]
    settings=list(itertools.product((.30,.45,.6,.8),(.15,.23,.31,.42),(.25,.38,.52,.68),(180000,320000,560000,850000)))
    for turn in range(count):
        for n,m,k in shapes:
            if turn==0:
                p=(.45,.31,.38,320000)
            else:
                p=settings[int(rng.integers(len(settings)))]
                # Mutate a previously measured design at this geometry.
                group=[r for r in old if (r["config"]["width"],r["config"]["packed_rows"],r["config"]["group"])==(n,m,k)]
                if group and rng.random()<.65:
                    parent=min(group,key=lambda r:max(r["energy"])*(1+max(0,r["noisy_rms"]/.085-1)*5+max(0,-r["gain"])*1.5))
                    c=parent["config"]
                    v=[c["write_angle"],c["tag_angle"],c["input_tap"],c["brightness"]]
                    axes=rng.choice(4,size=2,replace=False)
                    for j in axes:v[j]=p[j]
                    p=tuple(v)
            sf=2 if m==2 and n==64 and turn%2 else 1
            key=(n,m,k,*p,sf)
            if key in seeds:continue
            s=Setting(width=n,packed_rows=m,group=k,groups=max(1,4//k),write_angle=p[0],
                      tag_angle=p[1],input_tap=p[2],brightness=p[3],stride_factor=sf,
                      calibrate_stage=False,margin_db=.24)
            rec=getrow(s);append(file,rec);old.append(rec);seeds.add(key)


def holdout(seeds):
    recs=[json.loads(x) for x in (HERE/"packed-trials.jsonl").read_text().splitlines()]
    top=[]
    for shape in sorted({(r["config"]["width"],r["config"]["packed_rows"],r["config"]["group"]) for r in recs}):
        p=[r for r in recs if (r["config"]["width"],r["config"]["packed_rows"],r["config"]["group"])==shape]
        top.append(min(p,key=lambda r:max(r["energy"])*(1+max(0,.3-r["gain"])*.2+max(0,r["noisy_rms"]/.075-1)*6)))
    file=HERE/"packed-validation.jsonl"
    done={json.dumps(r["config"],sort_keys=True) for r in map(json.loads,file.read_text().splitlines())} if file.exists() else set()
    for seed in seeds:
        for r in top:
            s=Setting(**r["config"])
            s=replace(s,matrix_seed=seed,waveform_seed=seed*13,matter_seed=seed*7,
                      groups=max(1,12//s.group),calibrate_stage=True,margin_db=.19,
                      complex_probes=seed%2==1)
            key=json.dumps(asdict(s),sort_keys=True)
            if key not in done:
                append(file,getrow(s))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--basis",action="store_true");p.add_argument("--holdout",action="store_true")
    p.add_argument("--count",type=int,default=12);p.add_argument("--seeds",type=int,nargs="+",default=[94738,31077,99531])
    a=p.parse_args()
    if a.basis:
        rows=[weak_basis(n,m,s,h) for n,m,s in ((32,4,1),(48,2,1),(61,1,1),(64,1,1),(64,2,1),(64,2,2),(64,4,1),(128,2,1))
              for h in (0.,.002,.02)]
        (HERE/"packed-basis.json").write_text(json.dumps(rows,indent=2)+"\n")
    elif a.holdout: holdout(a.seeds)
    else: explore(a.count)
