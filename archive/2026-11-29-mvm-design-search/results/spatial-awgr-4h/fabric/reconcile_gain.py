"""Idempotent presentation of corrected dB for earlier imported AWGR replays.

Raw search logs preserve the events that actually guided their exploration.
The old Python expression repeated a list and recorded log10(amplitude). Read
the stage marker before applying the factor of 20. Re-rank every accepted trial
and every frozen static panel using these corrected field-gain values.
"""
from pathlib import Path
import csv,gzip,json
HERE=Path(__file__).resolve().parent
def correct(stage):
    if 'min_local_gain_db' not in stage:return stage
    raw=stage.get('gain_statistic_version',1)
    return {**stage,**{key:stage[key]*(20 if raw<2 else 1) for key in ('min_local_gain_db','median_local_gain_db')},'gain_statistic_version':2,'source_gain_version':raw}
def grade(q):
    a,b=q;return max(a['core_fJ_per_MAC'],b['core_fJ_per_MAC'])+100*max(0,a['ratio_full_field_rms']-.105)+80*max(0,b['ratio_full_field_rms']-.16)+12*max(0,-.08-min(a['min_local_gain_db'],b['min_local_gain_db']))
def marks(obj):
    if isinstance(obj,dict):
        if 'stage' in obj and all(isinstance(x,dict) and 'min_local_gain_db' in x for x in obj['stage']):
            yield [correct(a) for a in obj['stage']]
        else:
            for v in obj.values():yield from marks(v)
    elif isinstance(obj,list):
        for v in obj:yield from marks(v)
def run():
    rows=[];summ={}
    def add(path,tag,tr,e,st):
        a,b=st;s=grade(st);row=dict(file=path.name,family=tag,trial=tr,reported_score=e,corrected_score=s,stage1_fj=a['core_fJ_per_MAC'],stage2_fj=b['core_fJ_per_MAC'],
            stage1_rms=a['ratio_full_field_rms'],stage2_rms=b['ratio_full_field_rms'],stage1_min_db=a['min_local_gain_db'],stage2_min_db=b['min_local_gain_db'],
            stage1_median_db=a['median_local_gain_db'],stage2_median_db=b['median_local_gain_db'],source_gain_version=a['source_gain_version'])
        rows.append(row);k=path.name+'/'+str(tag)
        if k not in summ or s<summ[k]['corrected_score']:summ[k]=row
    for path in [HERE/'loaded-search.jsonl.gz',HERE/'active-search.jsonl.gz',HERE/'calibrated-fabric-search.jsonl.gz']:
        if not path.exists():continue
        try:
            with gzip.open(path,'rt') as f:
                for line in f:
                    r=json.loads(line)
                    if 'result' in r:add(path,r['family'],r['i'],r['score'],[correct(a) for a in r['result']['stage']])
        except (EOFError,json.JSONDecodeError):pass
    for name in ['first-loaded-100.json','interleaved-first-panel.json','interleaved-commutator-panel.json','first-physical-mask-fits.json','physical-feedback-mask-fits.json']:
        path=HERE/name
        if path.exists():
            for i,st in enumerate(marks(json.loads(path.read_text()))):add(path,'fixed',i,None,st)
    with gzip.open(HERE/'corrected-awgr-gain.csv.gz','wt',newline='') as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
    (HERE/'corrected-awgr-gain-frontiers.json').write_text(json.dumps(dict(records=len(rows),source_v1=sum(q['source_gain_version']==1 for q in rows),best_per_family=summ),indent=1)+'\n')
    print(len(rows),'corrected presentations')
if __name__=='__main__':run()
