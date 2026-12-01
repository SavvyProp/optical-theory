"""Record sustained changes in each numerical search with an independent wall clock."""
from datetime import datetime, timezone
from pathlib import Path
import json
import time

HERE=Path(__file__).resolve().parent
def summary():
    rows={}
    for f in [*HERE.glob('*/*status.json'),*HERE.glob('*/*-state.json')]:
        try:d=json.loads(f.read_text())
        except (OSError,ValueError):continue
        counters={k:v for k,v in d.items() if k in ('trials','accepted','completed','rows','errors','failures','screened','errors_since_resume','updated','updated_utc','update','utc','latest_utc','complete','ended') and isinstance(v,(str,int,bool))}
        counters['file_utc']=datetime.fromtimestamp(f.stat().st_mtime,timezone.utc).isoformat()
        rows[str(f.relative_to(HERE))]=counters
    return rows
def main():
    meta=json.loads((HERE/'campaign.json').read_text())
    deadline=datetime.fromisoformat(meta['deadline_utc']).timestamp()
    with (HERE/'activity.jsonl').open('a',buffering=1) as fp:
        while True:
            now=time.time()
            fp.write(json.dumps(dict(observed_utc=datetime.now(timezone.utc).isoformat(),workers=summary()),separators=(',',':'))+'\n')
            if now>=deadline:break
            time.sleep(min(55,max(0,deadline-now)))
if __name__=='__main__':main()
