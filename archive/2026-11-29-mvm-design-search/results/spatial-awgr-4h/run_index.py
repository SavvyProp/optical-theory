"""Count unique journal observations, distinguishing adaptive runs, geometry and repeated holdouts."""
from datetime import datetime,timezone
import gzip
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent
def counts(path):
    f=HERE/path
    if not f.exists():return None
    counter=dict(complete_json_records=0,records_with_scored_FOM=0,explicit_rejections=0,independent_validation_labels=0,first_record_time=None,last_record_time=None)
    try:
        with (gzip.open(f,'rt') if f.suffix=='.gz' else f.open()) as fp:
            for line in fp:
                if not line.endswith('\n'):continue
                x=json.loads(line);counter['complete_json_records']+=1
                if 'score' in x:counter['records_with_scored_FOM']+=1
                if any(k in x for k in ('failure','failed','rejected','error')):counter['explicit_rejections']+=1
                if x.get('phase') in ('heldout','holdout','audit','fresh'):counter['independent_validation_labels']+=1
                stamp=x.get('utc',x.get('timestamp_utc'))
                if stamp:
                    if counter['first_record_time'] is None:counter['first_record_time']=stamp
                    counter['last_record_time']=stamp
    except (EOFError,ValueError):pass
    return counter
def run():
    families={
       'Native transverse modes':['modes/weak-trials.jsonl','modes/loaded-search.jsonl','modes/guided.jsonl','modes/precision-guided.jsonl','modes/quadrature-guided.jsonl','modes/quadrature-retuned.jsonl'],
       'Physical permutations and stationary rings':['fabric/stationary-search.jsonl.gz','fabric/stationary-search-large.jsonl.gz','fabric/duplex-packet-trials.jsonl'],
       'Monarch and staggered tiles':['monarch/chart-search.jsonl.gz','monarch/physical-v2-search.jsonl.gz','monarch/wave-search.jsonl.gz','monarch/domain-profile-search.jsonl.gz','monarch/rail-code-integer-search.jsonl'],
       'Restoration and native codes':['parametric/'+x+'.jsonl' for x in ('physical-trials','serial-trials','gated-trials','fold-trials','packed-trials','hybrid-trials','stationary-edge-trials','joint-search','edge-trials','rf-search','idler-read')]+[str(x.relative_to(HERE)) for x in (HERE/'parametric').glob('spatial-*-training.jsonl')],
       'One-guide and sparse-comb candidates':['sidon/weak-trials.jsonl','sidon/loaded-trials.jsonl','intermodal/loaded.jsonl','multimode-guide/improvements.jsonl'],
       'Current and external gain':['carrier-gain/trials.jsonl','carrier-gain/replica-trials.jsonl','erbium/compensated.jsonl'],
       'Four-guide and single-rail baseline':['control/matched-trials.jsonl','control/fourguide-heldout.jsonl']}
    rows={g:{x:s for x in paths if (s:=counts(x)) is not None} for g,paths in families.items()}
    counts_by_group={g:sum(y['complete_json_records'] for y in v.values()) for g,v in rows.items()}
    checked=json.loads((HERE/'campaign.json').read_text())
    times=[json.loads(l)['observed_utc'] for l in (HERE/'activity.jsonl').open() if l.endswith('\n')]
    report=dict(started=checked['started_utc'],requested_deadline=checked['deadline_utc'],generated_utc=datetime.now(timezone.utc).isoformat(),
          watchdog_samples=len(times),first_sample=times[0],last_sample=times[-1],selected_workload_journal_records_by_family=counts_by_group,
          selected_workload_journal_records=sum(counts_by_group.values()),journals=rows,
          meaning='Each record is one evaluated setting, repeat or rejection in the named primary journals. These counts exclude geometric census combinations, most independent cross-checks and unlogged agent reasoning. Records are not a count of unrelated architectures.')
    (HERE/'run-index.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':run()
