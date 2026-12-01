"""Feedback-guided loaded physical replays, with a separate frontier per geometry.

Updates a plan file between batches so new semantic circuit proposals can enter
without restarting a running worker. Raw results and random seeds are durable.
"""
import argparse,datetime,gzip,json,random,time,sys,os
from math import prod,gcd,ceil
from pathlib import Path
from loaded_crt import settings,loaded
from geometry_budget import router_site
HERE=Path(__file__).resolve().parent

def pick(rng,name,family,elites,index):
    rad=tuple(family['radices']);m=prod(rad)
    c=settings(rad,family.get('stride',m+1),family.get('pitch',25.),family.get('order',0))
    c.update(family.get('defaults',{}));axes=family['axes']
    prev=elites.get(name,[]);parent=rng.choice(prev)['decisions'] if prev and rng.random()<.68 else {}
    decisions={k:parent[k] if k in parent and rng.random()<.72 and parent[k] in values else rng.choice(values) for k,values in axes.items()}
    c.update(decisions)
    S=c.get('interleaved_streams',2);T=1000/c['pitch'];slot=c['clock_ps']/S
    if gcd(S,m+1)!=1 or slot<T+8.:return None,decisions
    c['issue_ps']=(m+1)*slot
    c['device_seed']=rng.randrange(7000,7005)
    if c.get('process')=='proxy':
        ip=(m if c.get('chart')=='interleaved' else 1)*c['pitch'];op=(1 if c.get('chart')=='interleaved' else c['stride'])*c['pitch']
        c['fine_db_list']=[router_site(r,ip,'experimental-proxy',True)['db'] for r in rad]
        c['coarse_db_list']=[router_site(r,op,'experimental-proxy',False)['db'] for r in rad]
        c['awgr_xt_db']=-13.;c['mux_phase']=.35;c['demux_phase']=.035
    return c,decisions


def grade(q):
    a,b=q['stage'];p,w=a['ratio_full_field_rms'],b['ratio_full_field_rms'];g=min(a['min_local_gain_db'],b['min_local_gain_db'])
    return max(a['core_fJ_per_MAC'],b['core_fJ_per_MAC'])+100*max(0,p-.105)+80*max(0,w-.16)+12*max(0,-.08-g)


def run():
    p=argparse.ArgumentParser();p.add_argument('--name',default='loaded-search');p.add_argument('--plan',type=Path,default=HERE/'loaded-plan.json');p.add_argument('--seed',type=int,default=431330)
    p.add_argument('--deadline',default=json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']);a=p.parse_args()
    end=datetime.datetime.fromisoformat(a.deadline).timestamp();n=0;elites={};faults=0;last=None;begun=time.time()
    log=HERE/(a.name+'.jsonl.gz');state=HERE/(a.name+'-state.json')
    if state.exists():
        prev=json.loads(state.read_text());n=prev['rows'];elites=prev['elites'];faults=prev['faults'];begun=prev['start']
    rng=random.Random(a.seed+179*n)
    def status(done=False):
        tmp=state.with_suffix('.tmp');tmp.write_text(json.dumps(dict(start=begun,latest=time.time(),finished=done,rows=n,faults=faults,last=last,elites=elites),indent=1,allow_nan=False)+'\n');tmp.replace(state)
    while time.time()<end:
        plan=json.loads(a.plan.read_text());name=list(plan)[n%len(plan)];c,dec=pick(rng,name,plan[name],elites,n)
        if c is None:continue
        seed=rng.randrange(1,2**30)
        try:q=loaded(c,seed,calls=plan[name].get('calls',5),streams=plan[name].get('simulated_streams',2))
        except (ValueError,ArithmeticError) as exc:
            faults+=1;last=dict(family=name,problem=str(exc));status()
            if faults>=12 and faults>2*n:raise
            continue
        score=grade(q);r=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),i=n,family=name,seed=seed,decisions=dec,score=score,result=q)
        try:encoded=json.dumps(r,separators=(',',':'),allow_nan=False)
        except ValueError:
            faults+=1;n+=1;last=dict(family=name,problem='nonfinite nonlinear propagation',seed=seed);status()
            with gzip.open(log,'at',compresslevel=3) as f:f.write(json.dumps(dict(i=n-1,utc=r['utc'],family=name,seed=seed,decisions=dec,rejected=last['problem']))+'\n')
            continue
        # One independent gzip member per result keeps a live artifact readable.
        with gzip.open(log,'at',compresslevel=3) as f:f.write(encoded+'\n')
        best=elites.setdefault(name,[]);prior=next((i for i,e in enumerate(best) if e['decisions']==dec),None)
        item=dict(score=score,decisions=dec,seed=seed,trial=n)
        if prior is None:best.append(item)
        else:best[prior]={**item,'score':(best[prior]['score']+score)/2}
        best.sort(key=lambda e:e['score']);del best[6:]
        n+=1;last=dict(family=name,seed=seed,score=score);status()
    status(True)

if __name__=='__main__':run()
