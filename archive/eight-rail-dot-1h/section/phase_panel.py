"""Independent physical drift/phase probes with a frozen nominal calibration."""
from datetime import datetime,timezone
import json
from bus import HERE
from finite_search import observe

records=HERE/'phase-results.jsonl'
prev=[json.loads(s)['spec'] for s in records.read_text().splitlines()] if records.exists() else []
for s in json.loads((HERE/'phase-proposals.json').read_text()):
    if s not in prev:
        tic=datetime.now(timezone.utc).isoformat()
        r=observe(s)
        r.update(start_utc=tic,end_utc=datetime.now(timezone.utc).isoformat())
        with records.open('a') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
