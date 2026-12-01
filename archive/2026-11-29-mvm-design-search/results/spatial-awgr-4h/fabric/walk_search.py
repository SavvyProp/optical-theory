"""Adaptive, timed search of physical forward-only folded multi-bus MVMs.

Random dense matrix/device seeds are independent of architecture parameter
mutations. Promote the chosen configurations separately on fully held-out
96-vector sequences, fresh weights and other matrix/input distributions.
"""
import argparse,datetime,gzip,json,math,random,time
from pathlib import Path
from banked_star import config,replay
from bank_geometry import audit
HERE=Path(__file__).resolve().parent

def run():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',type=Path,default=HERE/'walk-plan.json');ap.add_argument('--name',default='walk-search');ap.add_argument('--seed',type=int,default=817195);ap.add_argument('--deadline',default=json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']);a=ap.parse_args()
    end=datetime.datetime.fromisoformat(a.deadline).timestamp();status=HERE/(a.name+'-state.json');log=HERE/(a.name+'.jsonl.gz')
    start=time.time();n=0;bests={};fail=0;last=''
    if status.exists():
        old=json.loads(status.read_text());n=old['trials'];bests=old['bests'];fail=old['rejected'];start=old['started']
    rg=random.Random(a.seed+251*n)
    def write(done=False):
        tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(dict(started=start,latest=time.time(),finished=done,trials=n,rejected=fail,last=last,bests=bests),indent=1,allow_nan=False)+'\n');tmp.replace(status)
    while time.time()<end:
        plan=json.loads(a.plan.read_text());family=list(plan)[n%len(plan)];spec=plan[family];h,m,d,pitch=spec['dims'];axes=spec['axes'];hs=bests.setdefault(family,[])
        prev=rg.choice(hs)['decisions'] if hs and rg.random()<.72 else {}
        pick={k:(prev[k] if k in prev and prev[k] in choices and rg.random()<.66 else rg.choice(choices)) for k,choices in axes.items()}
        g=pick['partial'];c=config(h,m,g,pitch,d,'uniform-walk');c.update(spec['fixed']);c.update(pick)
        gg=audit(h,m,d,g,pitch,c['clock_ps'],c['gate_length'],c['nr_streams'],fit_guard=c['fit_guard'])
        if not gg or not gg['schedule_ok']: continue
        c['issue_ps']=gg['issue_ps'];c['device_seed']=rg.randrange(11710,11720);seed=rg.randrange(1,2**30)
        # The 0.5/1.5 dB regimes separate an optimistic optical-assembly loss
        # target from an empirical fine-pitch AWG proxy. Neither prices drivers.
        if c['process']=='proxy':
            if g==m and g>2:c['port_db']=4.2;c['xt_db']=13.
            elif g>1:c['port_db']=2.55;c['xt_db']=20.
            else:c['port_db']=2.25;c['xt_db']=25.
        try:
            q=replay(c,seed,spec.get('calls',4),spec.get('sim_streams',1));a1,a2=q['layers'];worst=max(a1['reused_core_fj'],a2['reused_core_fj']);e1=a1['full_rms'];e2=a2['full_rms'];min_g=min(a1['min_local_gain_db'],a2['min_local_gain_db'])
            # One gain condition across both complete native stages. Optical
            # wrappers in prior search are held to the same comparators.
            score=worst+120*max(0,e1-.105)+100*max(0,e2-.155)+12*max(0,-.08-min_g)
            row=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),i=n,family=family,seed=seed,decisions=pick,score=score,
                     physical={k:v for k,v in gg.items() if k not in ('sites','input_macro')},result=q)
            encoded=json.dumps(row,separators=(',',':'),allow_nan=False)
        except (ValueError,ArithmeticError) as exc:
            fail+=1;last=dict(family=family,reason=str(exc),seed=seed)
            encoded=json.dumps(dict(i=n,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),family=family,seed=seed,decisions=pick,rejected=str(exc)))
        else:
            prior=next((i for i,v in enumerate(hs) if v['decisions']==pick),None)
            item=dict(score=score,decisions=pick,seed=seed,trial=n,core_fj=worst,field=[e1,e2],min_gain_db=min_g)
            if prior is None:hs.append(item)
            else:hs[prior]={**item,'score':(score+hs[prior]['score'])/2}
            hs.sort(key=lambda z:z['score']);del hs[6:];last=dict(family=family,score=score,seed=seed)
        with gzip.open(log,'at',compresslevel=3) as f:f.write(encoded+'\n')
        n+=1;write()
    write(True)

if __name__=='__main__':run()
