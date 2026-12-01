"""Sequential finite-comb sensitivity to calibrated and unmodeled residual spool GVD."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent.parent
PARENTS=dict(narrow=("run","00152-semantic"),fig2=("dispersion-run","00060-semantic"))

def panel():
    # Resource-neutral sequence: exactly one physical replay is active here.
    # Start with both error correlations at the two measured-phase tolerances.
    narrow=((10,10),(50,50),(50,-50),(-10,-10),(-50,-50),(-50,50),(10,-10),(-10,10))
    fig2=((10,10),(50,-50),(-50,50))
    rows=[]
    for idx in range(max(len(narrow),len(fig2))):
        for label,axis in (("narrow",narrow),("fig2",fig2)):
            if idx>=len(axis):
                continue
            run,trial=PARENTS[label]
            rawcfg=json.loads((BASE/run/"configs"/(trial+".json")).read_text())
            # Rebuild same physical parent directly from its named geometry.
            rawcfg.pop("extra_signal_return_db",None)
            rawcfg.pop("extra_partial_return_db",None)
            rawcfg.update(native_route_scenario="monolithic_place_spiral",error_through_release=True)
            sig,part=axis[idx]
            for known in (True,False):
                key=f"{label}_s{sig:+d}_p{part:+d}_"+("known" if known else "unknown")
                settings=dict(rawcfg,passive_signal_beta2_ps2_km=sig,passive_partial_beta2_ps2_km=part)
                if not known:
                    settings.update(calibrated_passive_signal_beta2_ps2_km=0.,
                                    calibrated_passive_partial_beta2_ps2_km=0.)
                rows.append((key,settings))
    return rows


def report():
    columns=("case","status","energy_fj_per_mac","rms1","rms2","gain_stage1_db","gain_stage2_db",
             "max_incident_matrix_pump_w","cold_weight_source_optical_fj_per_mac_stage1","cold_compiled_peak_field_stage1","rejection")
    tmp=HERE/f".comparison.{os.getpid()}.tmp"
    with tmp.open("w",newline="") as out:
        w=csv.writer(out);w.writerow(columns)
        paths=[(label+"_GVD0",BASE/run/"raw"/(trial+".json")) for label,(run,trial) in PARENTS.items()]
        paths += [(key,HERE/(key+".json")) for key,_ in panel()]
        for label,path in paths:
            if not path.exists():
                continue
            r=json.loads(path.read_text())
            if r["status"]!="ok":
                w.writerow([label,r["status"],*([None]*8),r["rejected"]]);continue
            a,b=r["stages"]
            peak=max(max(t["raw_meter"]["max_guide_pump_w_by_vector"]) for t in (a,b))
            w.writerow([label,"ok",fmean(s["fj_mac"] for s in (a,b)),a["whole_record_rms"],b["whole_record_rms"],
                        a["min_local_gain_db"],b["min_local_gain_db"],peak,a["raw_meter"]["weight_source_optical_pj"][0]*1000/1024**2,
                        a["raw_meter"]["peak_compiled_pump_field_before_trim"],None])
    tmp.replace(HERE/"comparison.csv")


def run():
    lock=(HERE/"study.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    for key,config in panel():
        dest=HERE/(key+".json")
        if not dest.exists():
            src=HERE/(key+".config.json")
            src.write_text(json.dumps(config,indent=1,allow_nan=False)+"\n")
            subprocess.run([sys.executable,str(BASE/"replay.py"),"--config",str(src),"--out",str(dest)],env=env,check=True)
        report()


if __name__=="__main__":
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--run",action="store_true")
    if arg.parse_args().run: run()
    else: report()
