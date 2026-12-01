"""Correct legacy 20*list(log10 field amplitude) statistics, preserving selection history."""
import datetime,gzip,hashlib,json,math,zlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
FILES=['early-independent.json','wave-search.jsonl.gz','physical-search.jsonl.gz','physical-v2-search.jsonl.gz','refinement-trials.jsonl.gz',
       'material-early.json','native-prefix-early.json','taper-finite-early.json','loaded-taper-early.json','intermodal-staggered-early.json','material-taper-early.json',
       'taper-fixed-holdouts.jsonl','common-calibration-holdouts.jsonl','slipping-early.json','slipping-seam.json','slip-common-capacity.jsonl','partial-fine-early.json',
       'fitted-slip-early.json','material-slip-early.json','reservoir-drift.jsonl']


def migrate(x):
    n=0
    if isinstance(x,dict):
        if x.get('gain_statistic_version')!=2 and ('min_local_gain_db' in x or 'median_local_gain_db' in x):
            for k in ['min_local_gain_db','median_local_gain_db']:
                if k in x:x[k]*=20
            x['gain_statistic_version']=2;n+=1
        for v in x.values():n+=migrate(v)
    elif isinstance(x,list):
        for v in x:n+=migrate(v)
    return n


def main():
    marks=[];front={}
    for fn in FILES:
        p=HERE/fn
        if not p.exists():continue
        raw=p.read_bytes();before=hashlib.sha256(raw).hexdigest();recover=False
        if fn.endswith('.gz'):
            z=zlib.decompressobj(31);raw=z.decompress(raw);recover=not z.eof
        many=fn.endswith('jsonl') or fn.endswith('jsonl.gz')
        if many:
            rows=[json.loads(l) for l in raw.splitlines(keepends=True) if l.endswith(b'\n')]
        else:rows=[json.loads(raw)]
        count=0
        for v in rows:
            count+=migrate(v)
            if isinstance(v,dict) and 'panel' in v and 'result' in v and 'stage' in v['result']:
                a,b=v['result']['stage'];gain=min(a['min_local_gain_db'],b['min_local_gain_db']);e=max(a['core_fJ_per_MAC'],b['core_fJ_per_MAC']);score=e+180*max(0,a['ratio_full_field_rms']-.1)+110*max(0,b['ratio_full_field_rms']-.15)+8*max(0,-.1-gain)
                key=f"{fn}::{v['panel']}";v['recomputed_balanced_score_v2']=score
                if key not in front or score<front[key]['score']:front[key]=dict(score=score,trial=v.get('trial'),config=v.get('config'),metrics=[e,a['ratio_full_field_rms'],b['ratio_full_field_rms'],gain])
        if count or recover:
            text=('\n'.join(json.dumps(q,separators=(',',':'),allow_nan=False) for q in rows)+'\n') if many else json.dumps(rows[0],indent=1,allow_nan=False)+'\n'
            data=text.encode();data=gzip.compress(data,compresslevel=3,mtime=0) if fn.endswith('.gz') else data
            tmp=HERE/(fn+'.gain.tmp');tmp.write_bytes(data);tmp.replace(p)
        marks.append(dict(file=fn,rows=len(rows),field_pairs=count,recovered_interrupted_gzip=recover,sha256_before=before,sha256_after=hashlib.sha256(p.read_bytes()).hexdigest()))
    # Stored elite tuples preserve the historical parent sampling/selection.
    for label,style in [('physical-state.json','old'),('physical-v2-state.json','old'),('refinement-state.json','refine')]:
        p=HERE/label
        if not p.exists():continue
        v=json.loads(p.read_text());n=0
        if v.get('gain_statistic_version')!=2:
            for group in v.get('elite',{}).values():
                if style=='old':
                    for row in group:
                        for metrics in row.get('metrics',[]):metrics[2]*=20;n+=1
                else:
                    for entry in group.values():entry['metrics'][3]*=20;n+=1
            v['gain_statistic_version']=2;v['score_history']='Historical search ranking used log10(amplitude). Revised scores and best candidates are in recomputed-front-v2.json.'
            p.write_text(json.dumps(v,indent=1));marks.append(dict(file=label,corrected_elite_metrics=n))
    (HERE/'recomputed-front-v2.json').write_text(json.dumps(front,indent=1))
    audit=HERE/'gain-accounting-correction.json'
    if not audit.exists() or any(x.get('field_pairs',0) for x in marks):
        audit.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),old='log10(abs(field projection)); a Python list was repeated 20 times',new='20*log10(abs(field projection))',applies_to='Tile.replay stage dictionaries; independent chain.py and external fabric implementations already used dB correctly',affected=marks),indent=2))

if __name__=='__main__':main()
