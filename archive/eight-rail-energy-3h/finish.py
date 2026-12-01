"""Collect all completed, independently timed campaigns using the reconciled RF ledger."""
from collections import Counter
import csv
from datetime import datetime,timezone
import json
from pathlib import Path

from campaign import metrics
from finalists import SEARCHES, populations, summarize
from reprice import write_scores


def finish(root):
    streams={}
    phases=Counter()
    counts=Counter()
    reasons=Counter()
    for sub in SEARCHES:
        directory=root/sub
        state=json.loads((directory/"campaign.json").read_text())
        if state["status"]!="complete" or state["in_flight"]:
            raise ValueError(f"Search workers still running in {sub}")
        local=Counter()
        for line in (directory/"trials.jsonl").read_text().splitlines():
            row=json.loads(line)
            result=row["result"]
            if result["status"]!="error":
                trace=json.loads((directory/"raw"/(row["id"]+".json")).read_text())
                result=metrics(trace)
            local[result["status"]]+=1
            phases[row["phase"]]+=1
            if result["status"]!="ok":
                reasons[result.get("reason","unspecified")]+=1
        if sum(local.values())!=state["completed"]:
            raise ValueError(f"Journal and completed count disagree in {sub}")
        counts.update(local)
        streams[sub]=dict(start=state["start_utc"],deadline=datetime.fromtimestamp(
            state["deadline_epoch"],timezone.utc).isoformat(),finished=state["finished_utc"],
            requested_seconds=state["requested_seconds"],elapsed_seconds=state["elapsed_seconds"],
            counts=dict(local))
        write_scores(directory,directory/"scores.csv")
    for blind,filename in ((False,"all-finalists.csv"),(True,"blind-finalists.csv")):
        rows=sorted(summarize(populations(root,blind_only=blind),root),key=lambda r:r["energy_mean_fj"])
        with (root/filename).open("w",newline="") as file:
            writer=csv.DictWriter(file,rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    output=dict(campaigns=streams,total_trials=sum(counts.values()),counts=dict(counts),phases=dict(phases),
                rejected_or_error_by_reason=dict(reasons),additional_qualification_trials_counted_here=False)
    (root/"search-summary.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    return output


if __name__=="__main__":
    r=finish(Path(__file__).resolve().parent)
    print(r["total_trials"],r["counts"],r["phases"])
