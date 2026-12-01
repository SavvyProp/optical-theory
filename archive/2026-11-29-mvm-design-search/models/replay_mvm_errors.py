"""Replay failed unique configurations from a development trial log with repaired evaluators."""
import argparse
import importlib
import json
import time
from pathlib import Path

from optimize_mvm import SEARCH_SEED, open_result, save_json, scalar


def run(directory, follow, seed):
    log = directory/"recovered.jsonl"
    key = lambda p,c: (p,json.dumps(c,sort_keys=True))
    done = set()
    if log.is_file():
        for line in log.read_text().splitlines():
            r = json.loads(line)
            done.add(key(r["provider"],r["config"]))
    with open_result(directory/"trials.jsonl") as source, log.open("a",buffering=1) as out:
        while True:
            while True:
                position = source.tell()
                line = source.readline()
                if not line or not line.endswith("\n"):
                    source.seek(position)
                    break
                row = json.loads(line)
                k = key(row["provider"],row["config"])
                if "error" not in row or k in done:
                    continue
                module = importlib.import_module(row["provider"])
                result = module.evaluate(row["config"],seed)
                record = dict(provider=row["provider"],config=row["config"],seed=seed,
                              first_failed_trial=row["trial"],result=result)
                out.write(json.dumps(record,allow_nan=False,default=scalar,separators=(",",":"))+"\n")
                done.add(k)
            complete = json.loads((directory/"status.json").read_text())["complete"]
            save_json(directory/"recovery-status.json",dict(replayed_unique=len(done),source_complete=complete))
            if not follow or complete:
                break
            time.sleep(15)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--follow",action="store_true")
    p.add_argument("--seed",type=int,default=SEARCH_SEED)
    args = p.parse_args()
    run(args.directory,args.follow,args.seed)
