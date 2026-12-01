"""Check each physical vector in a resident-weight block, including the last one."""
import argparse
import json
from pathlib import Path
from statistics import fmean
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from pricing_bridge import reprice_document


def summarize(path):
    r=reprice_document(json.loads(path.read_text()))
    cfg=r["settings"]
    stages=[]
    for stage in r["stages"]:
        err=stage["probe_relative_rms"]
        gain=stage["probe_local_gain_db"]
        meter=stage["raw_meter"]
        ledger=stage["ledger"]
        n=len(err)
        if len(gain)!=n or len(meter["weight_source_optical_pj"])!=n or n!=cfg["reads"]:
            raise ValueError("Energy, field error and local gain must each span the complete resident block.")
        thirds=[err[i*n//3:(i+1)*n//3] for i in range(3)]
        stages.append(dict(
            field_rms=stage["whole_record_rms"],first_error=err[0],last_error=err[-1],
            worst_error=max(err),worst_vector_one_based=1+err.index(max(err)),
            mean_error_by_third=[fmean(x) for x in thirds],
            minimum_local_gain_db=min(gain),last_local_gain_db=gain[-1],
            energy_fj_per_mac=ledger["total_fj_mac"],fresh_fj_per_mac=ledger["fresh_matrix_fj_mac"],
            fully_warm_fj_per_mac=ledger["hot_fj_mac"],parts_fj_per_mac=ledger["parts_fj_mac"]))
    return dict(source=path.name,per_matrix_vectors=cfg["calls"],matrix_pairs=1,
                amplifier_residence_assumed=cfg["amplifier_reads"],stages=stages,
                mean_energy_fj_per_mac=fmean(s["energy_fj_per_mac"] for s in stages))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw",type=Path,nargs="+")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    data=json.dumps([summarize(r) for r in args.raw],indent=2,allow_nan=False)+"\n"
    if args.out:
        args.out.write_text(data)
    else:
        print(data,end="")
