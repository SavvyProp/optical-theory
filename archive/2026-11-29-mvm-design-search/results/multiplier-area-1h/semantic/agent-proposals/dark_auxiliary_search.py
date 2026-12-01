"""Compare physical parameter changes and carry the lowest-error setting to held-out matrices."""

import argparse
import itertools
import json
from pathlib import Path
from types import SimpleNamespace

from dark_auxiliary_loaded import HERE, case


def assumptions(**updates):
    values=dict(width=64, pitch=25., bright=.08, rf=.7, returned=True, reference_db=.8,
                loss_db=2., guide_db=1.696, noise=True, pump_noise=True, kerr=1.,
                managed=True, kerr_imbalance=.01, mismatch=.003, pad=4, accuracy=7.,
                interface_db=.03, min_steps=4, inputs=4, calibrate=0, complex=False,
                trim_db=0., gain_cap_db=30., sat_pj=30., seed=261127)
    values.update(updates)
    return SimpleNamespace(**values)


def save(path, block):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(block,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def panel(cases, name, hypothesis):
    path=HERE/name
    record=dict(hypothesis=hypothesis, complete=False, rows=[])
    for options in cases:
        r=case(assumptions(**options))
        record["rows"].append(r)
        save(path,record)
    record["complete"]=True
    save(path,record)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("signals","physics","holdout","bright","widths","small_holdout"))
    args=p.parse_args()
    if args.mode=="signals":
        combos=itertools.product((.04,.12,.32),(.2,.6,1.4),(0.,1.696))
        panel((dict(bright=f,rf=r,guide_db=g,loss_db=.5 if g==0 else 2.,calibrate=3,trim_db=.3)
               for f,r,g in combos),"dark64-signal-search.json",
              "Balance optical source stiffness, internal brightness and calibration under two guide-loss budgets.")
    elif args.mode=="physics":
        cases=[
            dict(kerr=0,managed=False,mismatch=0.,guide_db=0.,loss_db=.5,noise=False,pump_noise=False,complex=True),
            dict(kerr=0,managed=False,mismatch=0.,guide_db=1.696,noise=False,pump_noise=False,complex=True),
            dict(kerr=0,managed=False,mismatch=.003,noise=True,pump_noise=False,complex=True),
            dict(kerr=0,managed=False,mismatch=.003,noise=True,pump_noise=True,complex=True),
            dict(kerr=1,managed=False,mismatch=.003,noise=True,pump_noise=True,complex=True),
            dict(kerr=1,managed=True,mismatch=.003,noise=True,pump_noise=True,complex=True),
        ]
        panel(cases,"dark64-physics-controls.json",
              "Individually expose finite-pump distortion, guide loss, signal ASE, pump shot noise and Kerr management.")
    elif args.mode=="bright":
        params=itertools.product((.36,.43,.48),(.4,.55,.75),(.12,.23))
        panel((dict(bright=f,rf=r,trim_db=m,calibrate=4,inputs=5) for f,r,m in params),
              "dark64-bright-search.json","The first search favored higher brightness. Test the available "
              "native guard-split optical budget and smaller gain trims at the measured guide-loss proxy.")
    elif args.mode=="widths":
        params=itertools.product((16,32,48),(.18,.36,.47),(.45,.7))
        panel((dict(width=n,bright=f,rf=r,trim_db=.2,calibrate=4,inputs=5) for n,f,r in params),
              "dark-native-widths.json","Test the same fixed-part-count construction and physical FWM "
              "guide at smaller native widths, preserving independent dense programs and native loaded ports.")
    elif args.mode=="small_holdout":
        cases=itertools.product((261129,261131,261133),(False,True),(.20,.32))
        panel((dict(width=32,bright=.36,rf=.7,trim_db=trim,seed=seed,inputs=16,calibrate=12,complex=iq)
               for seed,iq,trim in cases),"dark32-independent-validation.json",
              "The width-32 selection met both metrics in five vectors. Test three new dense matrix "
              "pairs and 16 independent vectors per pair with real or complex native inputs, including two margins.")
    else:
        learned=json.loads((HERE/"dark64-signal-search.json").read_text())["rows"]
        best=min((r for r in learned if r["assumptions"]["guide_db"]>0),
                 key=lambda r:r["native_two_stage_field_rms"]+max(0.,-r["worst_sampled_local_gain_db"])/20)
        cases=[]
        for seed,iq,returned in itertools.product((301127,401127),(False,True),(False,True)):
            from_trial=best["assumptions"]
            cases.append(dict(seed=seed,complex=iq,returned=returned,inputs=8,calibrate=5,
                              rf=from_trial["rf"],bright=from_trial["bright"],trim_db=from_trial["trim_db"]))
        panel(cases,"dark64-architecture-holdout.json",
              "Repeat selected reference/brightness policy on new matrices and columns, also removing both fixed-tone return loops.")


if __name__=="__main__":
    main()
