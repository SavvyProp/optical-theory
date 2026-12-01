"""Summarize candidate tradeoffs without averaging different hardware or material cards."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from campaign import metrics, read, signature


def aggregate(root, phases=None, brightness=None, challenge="dense"):
    groups = defaultdict(list)
    for line in (root/"trials.jsonl").read_text().splitlines():
        r = json.loads(line)
        c = r["config"]
        if r["result"]["status"] != "ok" or c["challenge"] != challenge:
            continue
        if phases and r["phase"] not in phases:
            continue
        if brightness and c["brightness"] != brightness:
            continue
        # Trace-level pricing also corrects journals written with the earlier RF schedule.
        r["result"] = metrics(read(root/"raw"/(r["id"]+".json")))
        if r["result"]["status"] != "ok":
            continue
        groups[signature(c,True)].append(r)
    items = []
    for records in groups.values():
        cfg = records[0]["config"]
        data = [r["result"] for r in records]
        items.append(dict(card=cfg["material_card"], energy=mean(x["energy"] for x in data),
                          rms1=max(x["rms"][0] for x in data), rms2=max(x["rms"][1] for x in data),
                          mingain=min(min(x["gain"]) for x in data), config=cfg,
                          seeds=len({r["config"]["seed"] for r in records}),
                          ids=[r["id"] for r in records]))
    return items


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--phase",action="append")
    ap.add_argument("--brightness",type=float,default=500000)
    ap.add_argument("--challenge",default="dense")
    ap.add_argument("--rms1",type=float,default=.16)
    ap.add_argument("--rms2",type=float,default=.24)
    ap.add_argument("--gain",type=float,default=-.1)
    ap.add_argument("--rows",type=int,default=3)
    a=ap.parse_args()
    state=read(a.root/"campaign.json")
    print(state["last_update"],state["status"],int(state["elapsed_seconds"]),"seconds",state["statuses"])
    if not (a.root/"trials.jsonl").exists():
        return
    items=aggregate(a.root,a.phase,a.brightness,a.challenge)
    for card in sorted({x["card"] for x in items}):
        subset=[x for x in items if x["card"]==card]
        passed=[x for x in subset if x["rms1"]<=a.rms1 and x["rms2"]<=a.rms2 and x["mingain"]>=a.gain]
        print(card, f"{len(passed)}/{len(subset)} configurations in this accuracy/gain band")
        for item in sorted(passed,key=lambda x:x["energy"])[:a.rows]:
            c=item["config"]
            print(" ",item["ids"],round(item["energy"],2),"fJ/MAC,",
                  [round(100*item[k],1) for k in ("rms1","rms2")],"%,",
                  round(item["mingain"],3),"dB, L",c["length_mm"],"mm, input",c["input_db"],
                  "dB /",c["input_mm"],"mm, row",c["row_db"],"dB /",c["row_mm"],"mm")
if __name__=="__main__":
    main()
