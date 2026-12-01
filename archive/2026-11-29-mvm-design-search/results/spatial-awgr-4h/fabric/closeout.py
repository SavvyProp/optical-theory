"""Seal the numerical evidence used for this four-hour routing campaign."""
from pathlib import Path
import datetime,hashlib,json
from family_comparison import run
from reconcile_gain import run as reconcile
HERE=Path(__file__).resolve().parent
END=datetime.datetime.fromisoformat('2026-11-28T10:09:03+00:00')

def state(fname):
    z=json.loads((HERE/fname).read_text());keep=('started','start','latest','latest_utc','updated','finished','completed','trials','rows','rejected','faults')
    return {k:v for k,v in z.items() if k in keep and isinstance(v,(int,float,bool,str,type(None)))}

def seal():
    now=datetime.datetime.now(datetime.timezone.utc)
    if now<END:raise ValueError('The registered four-hour deadline has not been reached.')
    run();reconcile();q=json.load((HERE/'family-comparison.json').open());meta={}
    scans=('routing-trials-status.json','active-search-state.json','loaded-search-state.json','walk-search-state.json','bandwidth-search-state.json','stationary-search-state.json','stationary-search-large-state.json','envelope-wide-state.json')
    for f in scans:
        if (HERE/f).exists():meta[f]=state(f)
    artifacts={}
    for f in sorted(HERE.iterdir()):
        if f.suffix in ('.jsonl','.csv','.gz') or f.name in ('comparison.json','family-comparison.json','finalist-freeze.json','README.md','facet-taper-two-pass.json'):
            h=hashlib.sha256();size=0
            with f.open('rb') as stream:
                while piece:=stream.read(1024*1024):h.update(piece);size+=len(piece)
            artifacts[f.name]={'bytes':size,'sha256':h.hexdigest()}
    data=dict(campaign_commenced='2026-11-28T06:09:03Z',campaign_deadline=END.isoformat(),seal_started_utc=now.isoformat(),sealed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        numerical_processes=meta,complete_fixed_groups=len(q['fixed_complete_fields']),physically_closed_racetrack_records=len(q['bend_screened_closed_tracks']),straight_facet_loaded_records=len(q['straight_facet_loaded_fields']),
        note='Status counts describe separate model families and fidelity levels. Hashes identify snapshot bytes present at closeout. Some raw producers append asynchronous results independently.',artifacts=artifacts)
    (HERE/'evidence-snapshot.json').write_text(json.dumps(data,indent=1)+'\n');print(data['sealed_utc'],len(artifacts))

if __name__=='__main__':seal()
