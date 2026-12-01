"""Feedback-guided search of event-checked, one-guide traveling-wave pipelines."""
import json,random,datetime,signal,math
from pathlib import Path
from interleaved_loops import model,calendar,clearance_calendar
D=Path(__file__).resolve().parent
deadline=datetime.datetime.fromisoformat(json.loads((D.parents[1]/'campaign.json').read_text())['deadline_utc'])
rng=random.Random(2811269)
p=D/'interleaved-adaptive.jsonl'
def rows():return [json.loads(l) for l in p.open()] if p.exists() else []
a=rows()
pool=[(n,k,l,r) for n in [24,32,36,40,48,56,60,64,72,80,84,96,112,120,128] for k in range(1,9) for l in [1,2,3]
      if n%(k*l)==0 and 3<=n//(k*l)<=19 and ((3*l-1)*n-2)*.025<=6.5 and l*(2*n-1)<=516 for r in ['one_coupler','clearance_gates']]
fields=dict(db=[22,23,24,25,26,27,28],br=[50000,75000,100000,150000,200000],tm=[2,3,4,5,6],eta=[.45,.55,.65,.75,.85,.93])
used=set()
def expired(*_):raise TimeoutError('bounded forward-evaluation time')
signal.signal(signal.SIGALRM,expired)
while datetime.datetime.now(datetime.timezone.utc)<deadline:
    candidate=len(a);goal=rng.choice(['fresh','shared','guides','fresh','shared','precision','density'])
    slope=4. if candidate%4<3 else 1.
    cap=rng.choice([64,128,256,516]);route= rng.choice([(.03,.03,40.),(.1,.05,35.),(.03,.03,40.),(.1,.05,35.),(.3,.1,30.)])
    def score(r):
        err=r['noisy_pair'];over=max(0.,err-.095)
        return dict(shared=r['same17_fj'],fresh=r['fresh_W_fj']/2.5,guides=r['installed_guides'],precision=100*err,
                    density=1000/r['useful_gmac_s_per_guide_at_1g'])[goal]+over*(200 if goal=='precision' else 400)
    feasible=[r for r in a if r.get('scheduled') and r.get('slope')==slope and r['source_teeth']<=cap]
    parent=None
    if feasible and rng.random()<.78:
        candidate_pool=sorted(feasible,key=score)[:max(1,math.ceil(len(feasible)*.24))];parent=rng.choice(candidate_pool)
        pgeom=(parent['n'],parent['k'],parent['l'],parent['routing'])
        source=dict(db=parent['db'],br=parent['brightness'],tm=parent['tm'],eta=parent['eta'])
        if rng.random()<.52:
            others=[g for g in pool if g[2]*(2*g[0]-1)<=cap and sum(v!=w for v,w in zip(g,pgeom))<=2]
            pgeom=rng.choice(others)
        for k in rng.sample(list(fields),rng.choice([1,1,2,3])):source[k]=rng.choice(fields[k])
    else:
        pgeom=rng.choice([g for g in pool if g[2]*(2*g[0]-1)<=cap]);source={k:rng.choice(v) for k,v in fields.items()}
    n,k,l,routing=pgeom
    try:
        f=calendar if routing=='one_coupler' else clearance_calendar
        c=f(n//(k*l),40*(1+(n//(k*l)-1)/n),12,db_cm=route[0]);t=f(l*source['tm'],40,12,db_cm=route[0])
        if min(c['net_slack_ps'],t['net_slack_ps'])<0:continue
    except ValueError:continue
    key=(*pgeom,*source.values(),*route,slope)
    if key in used:continue
    used.add(key);sid=rng.randrange(2**31)
    try:
        signal.alarm(50)
        r=model(n,k,l,source['tm'],source['db'],source['br'],sid,route[0],12,route[2],route[1],cols=16,up=16,routing=routing,slope=slope,eta=source['eta'])
    except (TimeoutError,ValueError,ArithmeticError,RuntimeError,AssertionError) as exc:
        r=dict(n=n,k=k,l=l,routing=routing,scheduled=False,error=str(exc),config=source,slope=slope,seed=sid)
    finally:signal.alarm(0)
    r.update(id=candidate,parent=None if parent is None else parent['id'],proposal_goal=goal,source_cap=cap,
             time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    if datetime.datetime.now(datetime.timezone.utc)>deadline:break
    with p.open('a') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
    a.append(r)
