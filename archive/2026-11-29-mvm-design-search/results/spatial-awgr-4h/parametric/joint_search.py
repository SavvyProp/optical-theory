"""Adapt loading, calibration, local guide count and usable comb width on physically synthesized TE0/TE1 returns."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import random
import time
import numpy as np
from joint_edge import HERE,OPA,ModalCoupon,MaterialBanks,RestoredBank,fixture,measure

def main():
    deadline=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    file=HERE/'joint-search.jsonl';pools={};i=0
    if file.exists():
        for ln in file.open():
            a=json.loads(ln);i=max(i,a['i']+1)
            if 'score' in a:pools.setdefault(a['group'],[]).append(a)
    anchor=next(z for z in map(json.loads,(HERE.parent/'fabric/joint-guarded-material.jsonl').open()) if
            z['index']==['joint-wide-guards=2,2,64,1,25','TE01-optimistic',0,'locked',554719,12,96,'dense'])
    plan=json.loads((HERE/'pilot-stationary-edge-settings.json').read_text())['cases']['0']
    cache={}
    while time.time()<deadline:
        rng=random.Random(4183811+i);reg=('TE01-optimistic','TE01-optimistic','TE01-moderate')[(i//4)%3]
        select=(128,192,128,256)[i%4];group=f'{select}-{reg}'
        cards=[]
        for name in ['joint-coded-wide.json','joint-coded-parallel.json']:
            f=HERE/name
            if f.exists():
                for k,device in json.loads(f.read_text()).items():
                    fields=k.split('-');h,L,F=map(int,fields[:3]);d={68:64,108:96,132:128,36:32,52:48}.get(F)
                    if d and d*h==select and k.endswith(reg):
                        cards.extend((name,h,L,F,d,ix) for ix in range(min(4,len(device['finalists']))))
        if not cards:
            i+=1
            if i%4==0:time.sleep(1.)
            continue
        elite=sorted(pools.get(group,[]),key=lambda a:a['score'])[:4];hold=bool(elite) and i//12%8==7
        if elite and (hold or rng.random()<.74):
            e=elite[0] if hold else rng.choice(elite);site=e['site'];g=e['g'];o=OPA(**e['o']);opt=e['opt'].copy();edge=e['edge'];fit=e['fit']
        else:
            site=rng.choice(cards);name,h,L,F,d,ix=site;g=rng.choice([j for j in (1,2,4) if L%j==0])
            o=OPA(**plan['o']);opt=dict(bright=rng.choice([40000,60000,80000,110000,150000]),
                gain_db=rng.choice([25.5,27.,28.2,29.3]),cap_db=30.8,trim_db=.4,fit_steps=5,fit_guard=2,
                output_shutter_ps=1.5,restorer_read_margin_ps=1.8,slices=3,model_fit=0,code_fit_steps=0)
            fit=8;edge=rng.choice([1.2,1.5,2.])
        name,h,L,F,d,ix=site
        if not hold:
            if rng.random()<.25:site=rng.choice(cards);name,h,L,F,d,ix=site;g=rng.choice([v for v in (1,2,4) if L%v==0])
            opt.update(bright=np.clip(opt['bright']*np.exp(rng.gauss(0,.15)),28000,180000),gain_db=np.clip(opt['gain_db']+rng.gauss(0,.4),23.,29.8),
                 trim_db=np.clip(opt['trim_db']+rng.gauss(0,.09),.01,1.1),fit_guard=rng.choice([0,2,4]),
                 code_fit_steps=1 if rng.random()<.18 else 0,code_fit_inputs=32,code_fit_target_db=.13)
            o=replace(o,pump_excess_db=np.clip(o.pump_excess_db+rng.gauss(0,.08),-.45,1.2),length_mm=np.clip(o.length_mm+rng.gauss(0,.45),8.,23.),
                      coupling=np.clip(o.coupling+rng.gauss(0,.05),.48,.93),slices=5,steps_per_slice=4)
            edge=np.clip(edge+rng.gauss(0,.18),.6,3.);fit=rng.choice([0,6,8,8])
        seed=619739+223*i;calls=96 if hold else 8;row=dict(i=i,group=group,site=site,g=g,opt=opt,o=asdict(o),edge=edge,fit=fit,seed=seed,
                                                              phase='holdout' if hold else 'fit')
        try:
            ck=(name,h,L,F,g,reg,ix)
            if ck not in cache:
                try:cache[ck]=fixture(anchor,F,L,25.,reg,g,ix,seed,name,h)
                except (ValueError,KeyError) as exc:cache[ck]=str(exc)
            q=cache[ck]
            if isinstance(q,str):raise ValueError(q)
            c=dict(q['result']['config'],**opt);coupon=ModalCoupon(**q['coupon'])
            class MaterialAdapter(MaterialBanks):
                def __init__(self,c,W,device):super().__init__(c,W,device,coupon=coupon)
            class MaterialRestorer(RestoredBank,MaterialAdapter):pass
            with np.errstate(over='raise',invalid='raise'):r=measure(c,q['geometry'],o,None,d,edge,seed,calls,fit=fit,engine=MaterialRestorer)
            a,b=r['layers'];area=r['occupied_optical_mm2']
            score=max(z['with_1V_gates_fj'] for z in (a,b))+180*max(0,a['whole_record_rms']-.10)+125*max(0,b['whole_record_rms']-.15)+5*max(0,-.1-min(z['min_local_gain_db'] for z in (a,b)))+.045*max(0,area-50)+.1*max(0,area-100)
            row.update(result=r,score=score,physical={k:v for k,v in q.items() if k!='result'});json.dumps(row,allow_nan=False)
            if not hold:pools.setdefault(group,[]).append(row)
        except (ArithmeticError,ValueError,KeyError) as ex:row['failed']=str(ex)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with file.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        i+=1
if __name__=='__main__':main()
