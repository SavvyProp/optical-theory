"""Verify and compress the reproducible raw numerical trials after completion."""
import gzip
import hashlib
import json
import shutil
import sqlite3
from guide_search import OUT,save


def digest(source):
    h=hashlib.sha256()
    while chunk:=source.read(4*1024*1024):h.update(chunk)
    return h.hexdigest()


def compress(path):
    archive=path.with_suffix(path.suffix+'.gz')
    with path.open('rb') as f:raw_hash=digest(f)
    temporary=archive.with_suffix('.tmp')
    with path.open('rb') as source, gzip.open(temporary,'wb',compresslevel=6) as target:
        shutil.copyfileobj(source,target,length=4*1024*1024)
    with gzip.open(temporary,'rb') as f:
        if digest(f)!=raw_hash:raise IOError(f'Compressed rows failed verification in {path.name}.')
    temporary.replace(archive)
    record=dict(file=archive.name,uncompressed_sha256=raw_hash,raw_bytes=path.stat().st_size,
                gzip_bytes=archive.stat().st_size)
    return record


def main():
    timing=json.loads((OUT/'guide-progress.json').read_text())
    if not timing['complete']:raise ValueError('Raw trials are still being written.')
    receipt=OUT/'raw-archive.json'
    if receipt.exists():return
    path=OUT/'guide-trials.sqlite'
    with sqlite3.connect(f'file:{path}?mode=ro',uri=True) as db:
        if db.execute('pragma integrity_check').fetchone()[0]!='ok':raise IOError('SQLite integrity check failed.')
        rows=db.execute('select count(*) from trials').fetchone()[0]
        if rows!=timing['trials']:raise IOError('SQLite row count disagrees with the timer.')
        unique=db.execute('select count(*) from (select distinct n,width,m,length,pad,coupling,material from trials)').fetchone()[0]
        panel=db.execute('select n,width,count(*) from trials group by n,width order by n,width').fetchall()
    amp=OUT/'amp-trials.jsonl'
    with amp.open() as f:
        amp_rows=sum(1 for line in f if json.loads(line)['calls']>0)
    files=[compress(path),compress(amp)]
    save(receipt,dict(guide_trials=rows,guide_distinct_settings=unique,guide_counts_by_size_and_width=panel,
                      amplifier_trials=amp_rows,files=files))
    for raw in (path,amp):raw.unlink()


if __name__=='__main__':main()
