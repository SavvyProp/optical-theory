"""Matched same-W test of two physically separate 64-guide arrays."""
import argparse
from datetime import datetime,timezone
import json
from math import sqrt
from pathlib import Path
import subprocess
import sys
import time


HERE=Path(__file__).resolve().parent


def feedback_for_passive_link(net_db,cycles):
    # Choose before probing the new devices, using only their specified passive
    # transfer and fixed residence. This includes the true fixed-coupler cold fill.
    amplitude=10**(-net_db/20)
    hot=1-1/cycles
    total=1+hot*amplitude*amplitude
    return 2*hot*amplitude/(total+sqrt(total*total-4*(hot*amplitude)**2))


def main(wait,deadline,pairs,only):
    while wait and (not (HERE.parent/"dual-routed-premium-shared.json").exists()
                    or not list(HERE.glob("balanced-*-held2.json"))):
        if deadline and datetime.now(timezone.utc)>=deadline:
            return
        time.sleep(10)
    held=sorted(HERE.glob("qualified-*-held-zero2.json")) or sorted(HERE.glob("balanced-*-held2.json"))
    if not held:
        raise ValueError("Two matched independent single-array holdouts are required before the batched test.")
    single=json.loads(held[-1].read_text())
    base=json.loads((HERE/"routed-normal.config.json").read_text())
    for k in tuple(base):
        if k in single["settings"]:
            base[k]=single["settings"][k]
    boost=single["row_boost_db"]
    m=single["stages"][0]["raw_meter"]
    ridge=m.get("mask_inverse_relative_ridge",0.)
    steps=m["field_calibration_iterations"]
    reg=m["field_calibration_regularization"]
    # Shared and independent sources use their own passive-optimal feedback.
    for tag,independent,seed,premium in [
            ("control",True,931205,False),("shared",False,931205,False),
            ("held-shared",False,190237,False),("held-control",True,190237,False),
            ("premium-control",True,931205,True),("premium-shared",False,931205,True)]:
        if only and tag not in only:
            continue
        out=HERE/("paired-"+tag+".json")
        if out.exists(): continue
        if deadline and (deadline-datetime.now(timezone.utc)).total_seconds()<360:
            break
        config=dict(base)
        if premium:
            config.update(return_db=1.7,amplifier_return_db=1.7,pricing={"pump_delivery_db":.7})
        guide_db=config["length_mm"]*.1  # selected narrow-ridge high-band 1.0 dB/cm
        local_db=.75
        trip=config["return_db"]+guide_db+(0 if independent else local_db+guide_db)
        config["feedback"]=feedback_for_passive_link(trip,config["reads"]//2)
        link=dict(independent_returns=independent,loss_db=local_db,gdd_ps2=.001,
                  second_row_boost_db=0. if independent else local_db+guide_db,chip_seed_shift=98123,
                  residual_timing_rms_fs=5.,residual_carrier_phase_rms=.02,
                  per_guide_phase_trim=False,unregistered_static_phases=True,register_static_path=True,
                  trim_hold_mw_per_site=1.,residual_static_rms_rad=.02,native_selector_er_db=25.,
                  native_interguide_db=25.25,workload="dense")
        cfg=HERE/("paired-"+tag+".config.json")
        ln=HERE/("paired-"+tag+".link.json")
        cfg.write_text(json.dumps(config,indent=2)+"\n")
        ln.write_text(json.dumps(link,indent=2)+"\n")
        cmd=[sys.executable,str(HERE/"physical.py"),"--config",str(cfg),"--out",str(out),
             "--balanced","--lane-pair",str(ln),"--seed",str(seed),"--calls",str(2*pairs),"--nodes","6",
             "--row-boost-db",str(boost),"--fit-steps",str(steps),"--fit-reg",str(reg),"--mask-ridge",str(ridge)]
        print("Starting paired",tag,"from",held[-1].name,flush=True)
        subprocess.run(cmd,check=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait-for-prior-validators",action="store_true")
    p.add_argument("--deadline-utc",type=datetime.fromisoformat)
    p.add_argument("--pairs",type=int,default=3,choices=range(2,49))
    p.add_argument("--only",nargs="+")
    a=p.parse_args()
    main(a.wait_for_prior_validators,a.deadline_utc,a.pairs,a.only)
