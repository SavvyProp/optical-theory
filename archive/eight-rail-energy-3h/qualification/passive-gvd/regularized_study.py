"""Run optical anti-diagonal inverses sequentially and report delivered spectral leakage."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
OUT=HERE/"bounded"


def candidates():
    return json.loads((HERE/"bounded-queue.json").read_text())


def partitions(records):
    power=sum(s["record_power"] for s in records)
    return [sum(s[f] for s in records)/power for f in ("outside_native_in_word_power","outside_word_power")]


def report():
    names=["case","status","stage","fj_per_mac","full_field_rms","minimum_local_gain_db","max_matrix_pump_w",
           "before_row_exterior_fraction","before_row_outside_word_fraction","delivered_exterior_fraction",
           "delivered_outside_word_fraction","linear_fit_inband_relative_rms","linear_fit_exterior_relative_rms","rejection"]
    OUT.mkdir(exist_ok=True)
    tmp=OUT/f".comparison.{os.getpid()}.tmp"
    with tmp.open("w",newline="") as fp:
        w=csv.writer(fp);w.writerow(names)
        for item in candidates():
            dest=OUT/(item[0]+".json")
            if not dest.exists(): continue
            r=json.loads(dest.read_text())
            if r["status"]!="ok":
                w.writerow([item[0],r["status"],*([None]*11),r["rejected"]]);continue
            for i,s in enumerate(r["stages"],start=1):
                m=s["raw_meter"];parts=m["spectral_partition"];fit=m["native_signed_fit"]
                ratios=[math.sqrt(fit[k]/fit["target_native"]) for k in ("native_residual","exterior_actual")] if fit else [None,None]
                w.writerow([item[0],"ok",i,s["fj_mac"],s["whole_record_rms"],s["min_local_gain_db"],
                            max(m["max_guide_pump_w_by_vector"]),*partitions(parts["before_row"]),
                            *partitions(parts["delivered"]),*ratios,None])
    tmp.replace(OUT/"comparison.csv")


def run(cutoff):
    # Share the lock with study.py, including while waiting for it to finish.
    lock=(HERE/"study.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    base=json.loads((HERE/"narrow_s+10_p+10_known.config.json").read_text())
    OUT.mkdir(exist_ok=True)
    while True:
        report()
        if cutoff and datetime.now(timezone.utc)>=datetime.fromisoformat(cutoff): break
        pending=[p for p in candidates() if not (OUT/(p[0]+".json")).exists()]
        if not pending: break
        name,s,p,cs,cp,ridge,weight,*overrides=pending[0]
        config=dict(base,passive_signal_beta2_ps2_km=s,passive_partial_beta2_ps2_km=p,
                    calibrated_passive_signal_beta2_ps2_km=cs,calibrated_passive_partial_beta2_ps2_km=cp)
        if overrides: config.update(overrides[0])
        filter_arg=["--filter-weight"] if config.pop("weight_by_output_filter",False) else []
        conf=OUT/(name+".config.json");dest=OUT/(name+".json")
        conf.write_text(json.dumps(config,indent=1,allow_nan=False)+"\n")
        subprocess.run([sys.executable,str(HERE/"regularized.py"),"--config",str(conf),"--out",str(dest),
                        "--ridge",str(ridge),"--exterior-weight",str(weight),*filter_arg],env=env,check=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",action="store_true")
    ap.add_argument("--stop-before-utc",help="Do not launch another case at or after this ISO timestamp.")
    args=ap.parse_args()
    if args.run: run(args.stop_before_utc)
    else: report()
