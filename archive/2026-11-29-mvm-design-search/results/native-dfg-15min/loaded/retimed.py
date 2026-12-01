import datetime,itertools,json,time
from study import HERE,evaluate,logrow
stop=datetime.datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
for s,d,b,e in itertools.product((.032,.008),(29.,28.5,28.,27.),(180000,130000),(.0,.2,.5)):
 for seed in (101,36117):
    if time.time()>=stop:quit()
    start=time.time()
    r=evaluate(4,d,b,s,seed,24,3,6,.989,.80,8,4,.10,1088.,1,1.,40.,.10,1,.01,24,e,40.,.05)
    r.update(finished_unix=time.time(),elapsed_s=time.time()-start)
    logrow(r,'retimed.jsonl')
