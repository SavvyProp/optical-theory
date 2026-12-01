"""Select representative parameters per hardware family; independent verification is separate."""
import collections,gzip,json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def summaries(name):
    groups=collections.defaultdict(lambda:collections.defaultdict(list))
    source=HERE/(name+'.jsonl')
    with (source.open() if source.exists() else gzip.open(str(source)+'.gz','rt')) as f:
        for l in f:
            try:d=json.loads(l)
            except ValueError:continue
            c=dict(d['config']);c.pop('seed');sig=json.dumps(c,sort_keys=True);groups[d['panel']][sig].append(d['result'])
    out={}
    for panel,fam in groups.items():
        ratings=[]
        for sig,rr in fam.items():
            avg=lambda k:sum(r[k] for r in rr)/len(rr)
            rms=avg('rms');cost=avg('fj_per_mac');gain=min(r.get('clean_min_gain_db',r['min_gain_db']) for r in rr)
            # Penalize excursions beyond the four-guide comparator's ~10.5% nominal RMS.
            penalty=330*max(0,rms-.102)+10*max(0,-.025-gain)+1/(len(rr)+1)
            ratings.append((cost+penalty,dict(rms=rms,fj=cost,gain=gain,examples=len(rr),config=json.loads(sig))))
        out[panel]=min(ratings,key=lambda x:x[0])[1]
    return out

if __name__=='__main__':
    import sys
    names=sys.argv[1:] or ['adaptive','revised','crt-trials','physical-trials','coarse-trials']
    for n in names:
        for k,r in summaries(n).items():
            print(k,round(r['rms'],3),round(r['fj'],2),round(r['gain'],2),r['examples'],r['config']['gain_db'],r['config']['trim_db'])
