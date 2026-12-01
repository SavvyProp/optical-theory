"""Apply the separate native-switch pulse schedule to all stored optical evidence."""
import argparse
import csv
import json
from pathlib import Path

from campaign import metrics
from pricing_bridge import reprice_document


def stages(raw, pricing=None):
    return reprice_document(raw, pricing=pricing).get("stages",[])


def score(raw):
    return metrics(raw)


def write_scores(run,output):
    with output.open("w",newline="") as stream:
        writer=csv.writer(stream,lineterminator="\n")
        writer.writerow(("id","phase","card","length_mm","brightness","seed","vectors","challenge",
                         "return_db","ingress_db","status","fj_mac","rms1","rms2","gain1_db","gain2_db","pump_boundary"))
        for line in (run/"trials.jsonl").read_text().splitlines():
            r=json.loads(line); c=r["config"]
            if r["result"]["status"]=="error":
                result={"status":"error"}
            else:
                result=score(json.loads((run/"raw"/(r["id"]+".json")).read_text()))
            writer.writerow((r["id"],r["phase"],c["material_card"],c["length_mm"],c["brightness"],
                             c["seed"],c["calls"],c["challenge"],c["return_db"],
                             result.get("ingress_db"),result["status"],
                             result.get("energy"),*result.get("rms",[None,None]),*result.get("gain",[None,None]),
                             result.get("pump_boundary")))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a=ap.parse_args()
    write_scores(a.run,a.out)
if __name__ == "__main__":
    main()
