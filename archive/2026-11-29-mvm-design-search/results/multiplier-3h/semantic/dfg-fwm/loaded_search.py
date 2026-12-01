"""Event-driven candidate mutation using explicit four-field loaded errors at
all three bounded native ports. Runs until the shared campaign UTC deadline."""
import argparse
from datetime import datetime,timezone
from functools import lru_cache
import json
from pathlib import Path
import random
import time
from math import pi
import numpy as np
from bs_modes import ROOT,BRIGHTNESS,relative
from temporal_depletion import prep,one_layer
from bounded_stress import make
from distribute import EU,stationary,qp

NOW=lambda:datetime.now(timezone.utc).isoformat()
OPTIONS={'n':[8,16,24,32,48],'b':[1,2,3,4],'cap_add':[0,8,16,32,64],'k':[1.15,1.35,1.55,1.75,2.05,2.4],
         'epi':[.3,.5,1.,2.,4.,8.1923],'life':[1,17],'spent':['weight','reference'],'refscale':[.4,.65,1.,1.5,2.5],
         'code':['none','formal'],'case':['constant','sign','dark','complex'],'pre_scale':[1.,1.5,2.5]}


@lru_cache(20)
def prepare(n,b,cap,k,code,case):
    w,v,x0,_,_=make(n,case,code)
    z=prep(w,b,cap,k,code,22);d=prep(v,b,cap,k,code,22)
    rg=np.random.default_rng(n*71+881)
    x=rg.normal(size=(5,n))+1j*rg.normal(size=(5,n));x/=np.max(np.maximum.reduce([abs(x),abs(x@w.T),abs(x@w.T@v.T)]),axis=1)[:,None]
    return w,v,z,d,np.vstack([x,x0])


def score(c):
    n,b=c['n'],c['b'];cap=n*b+c['cap_add'];w,v,a,d,x=prepare(n,b,cap,c['k'],c['code'],c['case'])
    pre=c['pre_scale']*max(1.,a['greq']/100,d['greq']/100)
    y,_,r=one_layer(a,x,pre,c['epi'],c['life'],c['spent'],reference_scale=c['refscale'])
    z,_,s=one_layer(d,y,pre,c['epi'],c['life'],c['spent'],reference_scale=c['refscale'])
    truth=x@w.T@v.T
    errs=np.linalg.norm(z-truth,axis=1)/np.linalg.norm(truth,axis=1)
    Q=qp(a,pre,1.58);Q2=d['H']@Q@d['H'].conj().T+qp(d,pre,1.58)
    noise=np.trace(Q2).real/BRIGHTNESS
    total=np.sqrt(errs**2+noise/np.sum(abs(truth)**2,axis=1)).max()
    f=1000/(2*n*n);pumpcold=pumpopt=amp=0.;maxmw=0.;maxpeak=0
    for p,oper,inp,out in ((a,r,x,y),(d,s,y,z)):
        ws,ref=stationary(p['parts'],c['epi'],c['life']);ws/=c['refscale'];ref*=c['refscale'];G=len(ws);r0=.99*10**(-1.1/10)
        # Exact fresh/startup plus an optimistic scalar-matched estimate over
        # repeated writes (true in-band tails require the 019 physical cavity).
        head=min(8,G*c['life']);ww=max(0.,min(1.,oper['mean_regular_matched_weight_energy_ratio']))
        rr=max(0.,min(1.,oper['mean_regular_matched_ref_energy_ratio']))
        fw=(1+(c['life']-1)*(1-r0*ww))/c['life']
        fr=(head+(G*c['life']-head)*(1-r0*rr))/(G*c['life'])
        pumpopt+=(ws.sum()*fw+ref*G*fr)/.25;pumpcold+=(ws.sum()+G*ref)/.25
        ppost=p['greq']/pre
        amp+=EU*((pre-1)*np.mean(np.sum(abs(inp)**2,axis=1))+(1-1/ppost)*np.mean(np.sum(abs(out)**2,axis=1)))/.121
        maxmw=max(maxmw,np.max(ws+ref)/.04)
        peak=max(float(wwt*np.max(abs(pp[2])**2)/pp[1]**2+ref) for wwt,pp in zip(ws,p['parts']))
        maxpeak=max(maxpeak,peak/.04)
    span=(cap+n-2)*.025;gain=10*np.log10(max(pre,a['greq']/pre,d['greq']/pre))
    passed=bool(total<=.1 and span<=6.5 and cap<=256 and gain<=20.000001 and maxmw<=100.)
    return dict(fresh_both_drives_fj_mac=(pumpcold+amp)*f,scheduled_partial_fj_mac=(pumpopt+amp)*f,
        timing_trace_amp_fj_mac=amp*f,worst_total_relative=float(total),worst_deterministic=float(max(errs)),
        targeted_bounded=float(errs[-1]),ordinary_rms=relative(z[:-1],truth[:-1]),gain_db=float(gain),
        native_max_in_test=float(max(np.max(abs(x@w.T)),np.max(abs(truth)),np.max(abs(x)))),
        useful_per_guide_visit=n*b,guide_visits_per_stage=len(a['parts']),source_teeth=cap,source_span_thz=(cap-1)*.025,
        raw_generated_span_thz=span,mean_slot_max_mw=float(maxmw),two_envelope_peak_mw=maxpeak,
        max_manley_rowe_invariant=max(r['max_integrator_invariant'],s['max_integrator_invariant']),eligible=passed)


def main():
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float);p.add_argument('--out',type=Path,default=ROOT)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    cutoff=datetime.fromisoformat(json.loads((ROOT.parent.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    if args.seconds:cutoff=min(cutoff,time.time()+args.seconds)
    path=args.out/'loaded-trials.jsonl';rng=random.Random(26112622);seen=set();best={};pop=[];ntrial=0;eligible=0;start=NOW()
    def ingest(row):
        nonlocal ntrial,eligible
        ntrial+=1;c,z=row['config'],row['metrics'];seen.add(json.dumps(c,sort_keys=True));eligible+=int(z['eligible'])
        tag=str((c['n'],c['life'],c['case']));pen=z['scheduled_partial_fj_mac']*.025+max(0,z['worst_total_relative']-.085)*55+max(0,z['mean_slot_max_mw']-100)*.04+max(0,z['raw_generated_span_thz']-6.5)*3
        pop.append((pen,ntrial,row));pop.sort(key=lambda q:q[:2]);del pop[32:]
        if z['eligible'] and (tag not in best or z['scheduled_partial_fj_mac']<best[tag]['metrics']['scheduled_partial_fj_mac']):best[tag]=row
    if path.exists():
        for ln in path.open():ingest(json.loads(ln))
    status=args.out/'loaded-status.json'
    with path.open('a',buffering=1) as log:
        while time.time()<cutoff:
            mark=time.time()
            for _ in range(100):
                if pop and rng.random()<.66:
                    parent=rng.choice(pop)[2];c=parent['config'].copy();m=parent['metrics']
                    if m['mean_slot_max_mw']>100:focus=['epi','refscale','b']
                    elif m['worst_total_relative']>.1:focus=['epi','refscale','spent','code','k','pre_scale']
                    elif m['raw_generated_span_thz']>6.5:focus=['n','cap_add','b']
                    else:focus=['epi','b','k','n','life']
                    change=rng.choice(focus);c[change]=rng.choice(OPTIONS[change])
                    if rng.random()<.4:
                        k=rng.choice(list(OPTIONS));c[k]=rng.choice(OPTIONS[k])
                    origin=parent['ordinal']
                else:c={k:rng.choice(v) for k,v in OPTIONS.items()};origin=None
                key=json.dumps(c,sort_keys=True)
                if key not in seen:break
            else:continue
            m=score(c);r=dict(ordinal=ntrial+1,utc=NOW(),parent_trial=origin,config=c,metrics=m)
            log.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n');ingest(r)
            rec=dict(started_utc=start,updated_utc=NOW(),until=datetime.fromtimestamp(cutoff,timezone.utc).isoformat(),
                trials=ntrial,eligible=eligible,status='running',gate='bounded native orthogonal stress plus five legal complex columns, 5 dB quantum NF, 20dB per stage, 100mW mean over 40ps, 256 teeth, 6.5THz postmix span; omitted local XPM, library, exact recurrent field and full overhead',best=best)
            tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(rec,separators=(',',':'))+'\n');tmp.replace(status)
            time.sleep(max(0.,min(1.-(time.time()-mark),cutoff-time.time())))
    if status.exists():
        rec=json.loads(status.read_text());rec.update(status='complete',ended_utc=NOW())
        tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(rec,separators=(',',':'))+'\n');tmp.replace(status)
if __name__=='__main__':main()
