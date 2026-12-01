import json
from type0_sweep import HERE,evaluate_fast
with (HERE/'type0-convergence.jsonl').open('w') as file:
    for p in (25.,40.,50.):
        for h in ('fit-0','fit-2','fit-0-rev'):
            for spec in ((1,256),(2,384),(4,384),(6,512)):
                c=dict(pitch=p,profile=h,hops=.15,port_db=1.4,db=29.,bright=180000,ns=spec[1],mult=spec[0])
                row=evaluate_fast(c)
                file.write(json.dumps(row)+'\n');file.flush()
