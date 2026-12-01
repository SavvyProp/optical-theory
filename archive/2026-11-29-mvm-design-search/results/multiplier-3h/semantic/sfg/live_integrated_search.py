"""Select physics-screened waveguide candidates, adapt gain margin and pump replenishment."""
import json,datetime,random,signal
from pathlib import Path
from integrated_native import case
D=Path(__file__).resolve().parent;fn=D/'integrated-adaptive.jsonl';source=D/'interleaved-adaptive.jsonl'
deadline=datetime.datetime.fromisoformat(json.loads((D.parents[1]/'campaign.json').read_text())['deadline_utc'])
def read(p):return [json.loads(l) for l in p.open()] if p.exists() else []
rr=read(fn);rng=random.Random(6261126+len(rr))
def expired(*_):raise TimeoutError('Full waveform deadline per candidate')
signal.signal(signal.SIGALRM,expired)
while datetime.datetime.now(datetime.timezone.utc)<deadline:
    prior=[s for s in read(source) if s.get('scheduled') and s['routing']=='clearance_gates' and s['noisy_pair']<.13 and s['n']<=96]
    if not prior:break
    slope=1. if len(rr)%4==2 else 4.
    hist=[r for r in rr if 'actual_each_stage_fj' in r and r['slope']==slope];base=[s for s in prior if s['slope']==slope] or prior
    goal=rng.choice(['energy','gain_margin','precision','part_count','fresh_energy'])
    def prior_cost(a):
        penalty=max(0.,a['noisy_pair']-.092)*400
        return penalty+dict(energy=a['same17_fj'],gain_margin=.5*a['same17_fj']+50*a['noisy_pair'],precision=a['noisy_pair']*100,
                            part_count=a['installed_guides'],fresh_energy=a['fresh_W_fj']/2.5)[goal]
    def measured(r):
        err=r['native_two_stage_weighted_rms'];g=min(t[0] for t in r['each_stage_heldout_gain_db_quantiles'])
        val=dict(energy=max(r['actual_each_stage_fj']),gain_margin=max(.0,-g)*40,precision=err*100,
                 part_count=r['installed_guides_per_MVM'],fresh_energy=max(r['fresh_weight_counterfactual_each_stage'])/2.5)[goal]
        return val+max(0.,err-.1)*350+max(0.,-g)*8
    parent=None
    if hist and rng.random()<.52:
        parent=min(rng.sample(hist,min(7,len(hist))),key=measured);p0=next((s for s in base if s['id']==parent['source_trial_id']),None)
    else:p0=None
    if p0 is None:
        ranked=sorted(base,key=prior_cost);p0=rng.choice(ranked[:max(3,len(ranked)//5)])
    if parent is not None and parent.get('source_trial_id')==p0['id']:
        old_margin=parent['gain_margin_db'];floor=min(t[0] for t in parent['each_stage_heldout_gain_db_quantiles'])
        margin=max(0.,min(.8,old_margin-floor+rng.choice([-.05,0.,.08,.15])))
        cpl=max(.55,min(.86,parent['feedback_coupler']+rng.choice([-.07,0.,.06])))
    else:
        margin=rng.choice([0.,.1,.2,.35]);cpl=rng.choice([.65,.72,.8])
    sid=rng.randrange(2**30);sat=rng.choice([5.,10.]);nf=3.01 if len(rr)%5 else 5.
    try:
        signal.alarm(65)
        r=case(p0['n'],p0['k'],p0['l'],p0['tm'],p0['db'],p0['brightness'],p0['slope'],p0['eta'],p0['propagation_db_cm'],
               p0['extinction_db'],p0['gate_insertion_db'],sid,'dense',sat,p0['db']+3,nf,True,streams=2,gain_margin_db=margin,feedback_coupler=cpl)
    except (ValueError,RuntimeError,TimeoutError,AssertionError,ArithmeticError) as exc:r=dict(error=str(exc),gain_margin_db=margin,feedback_coupler=cpl)
    finally:signal.alarm(0)
    if datetime.datetime.now(datetime.timezone.utc)>deadline:break
    r.update(id=len(rr),source_trial_id=p0['id'],parent_integrated_trial=(parent['id'] if parent else None),objective=goal,
             time_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seed=sid)
    with fn.open('a') as f:f.write(json.dumps(r,allow_nan=False)+'\n')
    rr.append(r)
