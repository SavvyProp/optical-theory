"""Reprice all Fig. 2c length comparisons at the currently reconciled RF pulse schedule."""
import csv
import json
from pathlib import Path
from statistics import mean
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from pricing_bridge import reprice_document


def table():
    files = dict((p.stem,p) for p in HERE.glob("*.json") if ".config." not in p.name)
    files["nominal-l075"] = HERE.parent / "physical-gauss6.json"
    rows=[]
    for key,path in sorted(files.items()):
        result=reprice_document(json.loads(path.read_text()))
        s=result["stages"]
        rows.append(dict(case=key,guide_mm=result["settings"]["length_mm"],
                         rf_schedule=result["rf_schedule"],fj_mac=mean(a["fj_mac"] for a in s),
                         earlier_common_rf_fj_mac=mean(a["ledger_legacy_common_return"]["total_fj_mac"] for a in s),
                         rms_1=s[0]["whole_record_rms"],rms_2=s[1]["whole_record_rms"],
                         min_gain_1_db=s[0]["min_local_gain_db"],min_gain_2_db=s[1]["min_local_gain_db"]))
    return rows


if __name__=="__main__":
    rows=table()
    with (HERE/"comparison.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
