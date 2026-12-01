"""Propagate finite-precision supplied pumps through chosen dense optical MVM circuits."""
import argparse
import importlib
import json
from pathlib import Path

from optimize_mvm import scalar


def run(candidates,ids,path,seed):
    selected = [c for c in candidates if c["id"] in ids]
    if len(selected)!=len(set(ids)):
        raise ValueError("Unknown or duplicate configuration ID")
    seen = set()
    if path.is_file():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            seen.add((row["id"],row["bits"],row["range_policy"],row["seed"]))
    with path.open("a",buffering=1) as out:
        for row in selected:
            for bits,mode in [(8,"fixed"),(10,"fixed"),(12,"fixed"),(8,"matrix"),(8,"packet")]:
                if (row["id"],bits,mode,seed) in seen:
                    continue
                p = row["provider"]
                if p=="search_rows" or p=="search_hankel":
                    cfg = dict(row["config"],weight_bits=bits,quantizer=mode)
                elif p=="search_archive" and row["config"]["design"] in ("bounded launch","charge SFG","circular SFG"):
                    cfg = dict(row["config"],settings=dict(row["config"]["settings"],weight_bits=bits,quantizer=mode))
                else:
                    raise ValueError(f"Unsupported pump-quantization model: {p}")
                r = importlib.import_module(p).validate(cfg,seed)
                summary = dict(id=row["id"],provider=p,config=cfg,bits=bits,range_policy=mode,
                               seed=seed,matrices=r["matrix_count"],field_rms=r["rms"],worst_matrix=r["rms_worst"],
                               field_regime=r["regime"])
                out.write(json.dumps(summary,default=scalar,allow_nan=False)+"\n")


if __name__=="__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("shortlist",type=Path)
    cmd.add_argument("--ids",nargs="+",required=True)
    cmd.add_argument("--output",type=Path,required=True)
    cmd.add_argument("--seed",type=int,default=1837429)
    a=cmd.parse_args()
    run(json.loads(a.shortlist.read_text()),a.ids,a.output,a.seed)
