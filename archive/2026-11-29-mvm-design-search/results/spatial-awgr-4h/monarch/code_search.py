import json,time,os
from pathlib import Path
from rail_codes import solve
HERE=Path(__file__).resolve().parent

def main():
    path=HERE/'rail-code-integer-search.jsonl';done=set()
    if path.exists():done={(x['m'],x['k'],x['max_base'],x['depth'],x['balanced']) for x in map(json.loads,path.open())}
    with path.open('a',buffering=1) as out:
        for pitch in [100.,200.,50.,25.]:
            for k in ([6,5,4,3,7,8] if pitch<=100 else [4,3,5,6,2,8]):
                for m in [8,6,5,4]:
                    if k>m:continue
                    cap=int(6500/(2*pitch))-(k-1);lower=k*(k-1)-(k-1)
                    for d in [1,2]:
                        if d==1 and cap<lower:continue
                        room=min(cap,lower+2 if d==1 else max(0,lower//2+2));
                        for b in sorted(set([room,cap]),reverse=True):
                            for bal in [True,False]:
                                key=(m,k,b,d,bal)
                                if key in done:continue
                                t=time.time();r=solve(m,k,b,d,bal,2.);r['tested_at_pitch_GHz']=pitch;r['wall_s']=time.time()-t
                                out.write(json.dumps(r,separators=(',',':'))+'\n');done.add(key)
if __name__=='__main__':main()
