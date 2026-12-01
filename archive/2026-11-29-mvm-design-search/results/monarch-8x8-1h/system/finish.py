"""Finalize a completed timed search and optionally compress its exploratory trials losslessly."""
import argparse,datetime as dt,gzip,hashlib,json,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent;OUT=HERE.parent
NAMES=['adaptive','revised','crt-trials','physical-trials','coarse-trials','gain-refinement','phase-refinement','star-phase-refinement','radix-trials']
START=dt.datetime.fromisoformat('2026-11-28T02:00:53+00:00');END=START+dt.timedelta(hours=1)
def digest(f):
    h=hashlib.sha256()
    for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()

def finalize(compress):
    now=dt.datetime.now(dt.timezone.utc)
    if now<END:raise SystemExit('The requested hour is still running.')
    runs=[]
    for n in NAMES:
        p=HERE/(n+'.jsonl');z=HERE/(n+'.jsonl.gz')
        if p.exists() and compress:
            with p.open('rb') as src,gzip.open(z,'wb',compresslevel=5) as out:shutil.copyfileobj(src,out)
            with p.open('rb') as src,gzip.open(z,'rb') as copy:
                if digest(src)!=digest(copy):raise RuntimeError('Trial archive mismatch')
            p.unlink()
        file=z if z.exists() else p
        with (gzip.open(z,'rt') if z.exists() else p.open()) as f:
            count=0;first=last=None;families=set()
            for line in f:
                e=json.loads(line);count+=1
                families.add(e['panel'])
                if e.get('utc'):first=first or e['utc'];last=e['utc']
        runs.append(dict(trace=str(file.relative_to(OUT)),numerical_evaluations=count,panels=len(families),first_timestamp=first,last_timestamp=last))
    out=dict(start_utc=START.isoformat(),requested_end_utc=END.isoformat(),verified_at_utc=now.isoformat(timespec='seconds'),requested_elapsed_seconds=3600,completed=True,system_search_rows=sum(r['numerical_evaluations'] for r in runs),searches=runs,
       counts_note='Counts stochastic system parameter evaluations, including repeated settings and matrices. Independent holdouts, algebraic tests and component sweeps are additional. The rows are not distinct physical architectures.')
    (OUT/'campaign-status.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--compress',action='store_true');finalize(p.parse_args().compress)
