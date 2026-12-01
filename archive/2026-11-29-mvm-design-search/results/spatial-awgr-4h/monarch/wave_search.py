"""Time-limited, adaptive and reproducible two-stage packet trials."""
import argparse, datetime, gzip, json, random, time
from pathlib import Path
from tile_packet import replay

HERE=Path(__file__).resolve().parent


def candidate(rng,index,panels,bests):
    panel=list(panels)[index%len(panels)]; settings=panels[panel]
    def draw(axis):
        return {k:rng.choice(v) for k,v in axis.items()}
    c={**settings['fixed'],**draw(settings['axes'])}
    best=bests.setdefault(panel,[])
    if best and rng.random()<.60:
        previous=rng.choice(best)[1]
        c.update({k:previous[k] for k in settings['axes'] if rng.random()<.7})
    c['device_seed']=rng.randint(1000,1200) if c.get('random_device',False) else 701
    c['samples']=max(192,2*(c['m']-1)*c['stride']+4*c['k']+16,c.get('samples',256))
    return panel,c


def run(until,plan,name,seed,reload_interval=30):
    rng=random.Random(seed);n=0;errors=0;best={}; end=datetime.datetime.fromisoformat(until).timestamp()
    last=-1e10
    with gzip.open(HERE/(name+'.jsonl.gz'),'at',compresslevel=3) as stream:
        while time.time()<end:
            if time.monotonic()-last>=reload_interval:
                plans=json.loads((HERE/plan).read_text());last=time.monotonic();stream.flush()
            panel,c=candidate(rng,n,plans,best)
            try:
                row=replay(c,rng.randint(1,2**30),calls=c.get('calls',5),streams=c.get('streams',2))
            except (ValueError,FloatingPointError,ArithmeticError) as e:
                errors+=1; n+=1
                if errors>=20 and errors>n//2:raise
                continue
            s0,s1=row['stage']
            rate=s0['core_fJ_per_MAC']
            score=rate+150*max(0.,s0['ratio_full_field_rms']-.105)+70*max(0.,s1['ratio_full_field_rms']-.16)+7*max(0,-.08-s0['min_local_gain_db'])+3*max(0,-.12-s1['min_local_gain_db'])
            sig=lambda c:tuple((k,c[k]) for k in plans[panel]['axes'])
            prior=next((j for j,p in enumerate(best[panel]) if sig(p[1])==sig(c)),None)
            if prior is not None:
                best[panel][prior]=((score+best[panel][prior][0])/2,c)
            else:
                best[panel].append((score,c))
            best[panel].sort(key=lambda p:p[0]);del best[panel][7:]
            n+=1
            stream.write(json.dumps(dict(t=time.time(),trial=n,panel=panel,score=score,config=c,result={k:v for k,v in row.items() if k!='settings'}),separators=(',',':'),allow_nan=False)+'\n')
            if n%25==1:
                tmp=HERE/(name+'-state.tmp');tmp.write_text(json.dumps(dict(t=time.time(),trials=n,errors=errors,best=best),indent=1));tmp.replace(HERE/(name+'-state.json'));stream.flush()
    (HERE/(name+'-final.json')).write_text(json.dumps(dict(t=time.time(),trials=n,errors=errors,best=best),indent=1))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--until',required=True);ap.add_argument('--plan',default='wave-plan.json');ap.add_argument('--name',default='wave-search');ap.add_argument('--seed',type=int,default=703195);a=ap.parse_args();run(a.until,a.plan,a.name,a.seed)
