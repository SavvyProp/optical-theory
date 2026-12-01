"""Evaluate archive Walsh rail mixing on concentrated, hidden-concentrated and dense vectors."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import csv
import json
from pathlib import Path

from cascade import Candidate
from qualify import run

HERE=Path(__file__).resolve().parent

def main():
    dest=HERE/'rail-mixing'
    dest.mkdir(exist_ok=True)
    fixed=json.loads((HERE/'first-holdouts/proposals.json').read_text())['cases']
    tasks=[]
    for name in ('energy','passive'):
        base=Candidate(**fixed[name]['settings'])
        for mix,loss in [(False,.0),(True,.3),(True,.75)]:
            c=replace(base,rail_mixers=mix,mixer_insertion_db=loss)
            lab=f"{name}-{'H' if mix else 'plain'}-{loss:.2f}"
            for challenge in ('dense','focus','hidden_focus','single_coordinate'):
                tasks.append((lab,asdict(c),715909,12,challenge,'nominal',str(dest)))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(run,tasks))
    with (dest/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0].keys());w.writeheader();w.writerows(rows)


if __name__=='__main__':
    main()
