"""Verify the elapsed search, completed full replays, and the raw guide search archive."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile

from compare import HERE, main as compare


def digest(stream):
    h=hashlib.sha256()
    for chunk in iter(lambda:stream.read(1024**2),b""):
        h.update(chunk)
    return h.hexdigest()


def audit(pack):
    clock=json.loads((HERE/"guide-progress.json").read_text())
    if not clock["complete"] or clock["active_seconds"]<clock["requested_seconds"]:
        raise RuntimeError("The timed search is still active.")
    compressed=HERE/"guide-trials.sqlite.gz"
    original=HERE/"guide-trials.sqlite"
    with tempfile.TemporaryDirectory() as temp:
        raw=original
        if not raw.exists():
            raw=Path(temp)/"guide-trials.sqlite"
            with gzip.open(compressed,"rb") as inp, raw.open("wb") as out:
                shutil.copyfileobj(inp,out)
        with sqlite3.connect(f"file:{raw}?mode=ro",uri=True) as db:
            integrity=db.execute("pragma integrity_check").fetchall()
            assert integrity==[("ok",)], integrity
            nr,=db.execute("select count(*) from trials").fetchone()
            nx,=db.execute("""select count(*) from
                (select 1 from trials group by m,length,pad,coupling,material,last_anchor)""").fetchone()
            breakdown=db.execute("select m, material, count(*) from trials group by m, material").fetchall()
            assert nr==clock["trials"]
        with raw.open("rb") as f:
            raw_hash=digest(f)
        if pack:
            archived=compressed.with_suffix(".gz.tmp")
            with raw.open("rb") as source, gzip.open(archived,"wb",compresslevel=6) as target:
                shutil.copyfileobj(source,target)
            with gzip.open(archived,"rb") as f:
                assert digest(f)==raw_hash
            archived.replace(compressed)
        elif compressed.exists():
            with gzip.open(compressed,"rb") as f:
                if digest(f)!=raw_hash:
                    raise ValueError("The compressed guide archive differs from its SQLite source.")
        raw_bytes=raw.stat().st_size
    compare()
    with (HERE/"system-comparison.csv").open() as f:
        records=list(csv.DictReader(f))
    errors={}
    for file in ("joint/trials.jsonl","frontier/trials.jsonl","replay/events.jsonl"):
        rows=[json.loads(line) for line in (HERE/file).read_text().splitlines() if line.strip()]
        errors[file]=[row for row in rows if row.get("exit_code",row.get("exit",0))]
    final=dict(timing=clock,guide_sha256_uncompressed=raw_hash,raw_bytes=raw_bytes,
               gzip_bytes=compressed.stat().st_size if compressed.exists() else None,
               sqlite_integrity="ok",sampled_guide_configurations=nx,guide_evaluations=nr,
               guide_trials_by_width_and_material=breakdown,completed_system_comparisons=len(records),
               compared_stage_vectors=2*sum(int(r["vectors_per_matrix"]) for r in records),
               by_effective_rows={str(m):sum(int(r["m"])==m for r in records) for m in (32,64,128)},
               calibration_probe_pairs_in_addition=len(list((HERE/"calibration").glob("probe-*.json"))),
               recorded_worker_failures=errors)
    (HERE/"summary.json").write_text(json.dumps(final,indent=1)+"\n")
    print("verified",nr,"guide trials,",nx,"distinct configurations,",len(records),"loaded systems")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pack",action="store_true")
    audit(p.parse_args().pack)
