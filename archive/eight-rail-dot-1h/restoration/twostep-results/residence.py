"""Qualified split output pump behavior over many consecutive independent vectors."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from replay import HERE,trial

if __name__=='__main__':
    f=json.loads((HERE/'frozen.json').read_text())['models']
    cases=[(f['balanced'],591687,512,'dense','balanced-512-reads'),
           (f['low-peak'],239859,256,'dense','low-peak-256-reads')]
    with ProcessPoolExecutor(2) as p: rows=list(p.map(trial,cases))
    (HERE/'residence.json').write_text(json.dumps(rows,indent=1)+'\n')
