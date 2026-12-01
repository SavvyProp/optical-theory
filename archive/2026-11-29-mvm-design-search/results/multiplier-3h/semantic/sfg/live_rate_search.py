"""Match source span, width, slope and 1 Gvector/s block energy while adapting native diagonal designs."""
import json,math,signal
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from partial_diagonals import trial
from rate_schedule import rate
from inverse_program import PHOTON_PJ,SOA
BASE=Path(__file__).resolve().parent;OUT=BASE/'rate-adaptive.jsonl'
END=datetime.fromisoformat(json.loads((BASE.parents[1]/'campaign.json').read_text())['deadline_utc'])
rng=np.random.default_rng(261126579)
def merit(r,objective):
    v=r['fresh_W_1g'] if objective=='fresh' else r['same17_1g']
    if objective=='guides':v=.32*v+1.25*r['installed']
    if objective=='throughput':v=.3*v+.35*r['compute_visits']+.18*r['terminal_visits']
    return v*(1+12*max(0,r['noisy_pair']-.09))**2
def main():
    past=list(map(json.loads,OUT.read_text().splitlines())) if OUT.exists() else [];rng.random(len(past))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError()))
    with OUT.open('a',buffering=1) as f:
        while datetime.now(timezone.utc)<END:
            n=int(rng.choice([24,32,48,64,80,96,128],p=[.08,.11,.22,.22,.16,.13,.08]))
            cap=int(rng.choice([64,128,256,516]));slope=float(rng.choice([1.,4.],p=[.55,.45]))
            obj=str(rng.choice(['fresh','resident','guides','throughput']))
            if n>cap:continue
            allowed=[(l,p) for l in range(1,5) for p in sorted({round((n-1)*v) for v in [0,.2,.35,.5,.7,.85,1.]})
                     if l*(n+p)<=cap and (l-1)*(2*n+p)+n+p<=261]
            if not allowed:continue
            keep=[v for v in past if v['n']==n and v['slope']==slope and (v['lanes'],v['p']) in allowed]
            if keep and rng.random()<.8:
                top=sorted(keep,key=lambda z:merit(z,obj))[:5];src=top[int(rng.integers(len(top)))]
                vals=[(src['lanes'],src['p']),src['k'],src['db'],src['brightness'],src['target'],src['terminal_repeat']]
                change=int(rng.integers(6));parent=src['id']
            else:vals=[None]*6;change=-1;parent=None
            axes=[allowed,[1,2,3,4,5,6,8],[20,22,23,24,25,26],[60000,90000,130000],[.45,.65,.8,.93],[1,2,3,4]]
            for j,axis in enumerate(axes):
                if parent is None or (j==change and len(past)%7):vals[j]=axis[int(rng.integers(len(axis)))]
            (l,p),k,db,brightness,eta,repeat=vals
            if k*l>n or math.ceil(n/(k*l))>35:continue
            seed=int(rng.integers(1e8))
            try:
                signal.alarm(55)
                z=trial(n,k,l,p,db,brightness,seed,eta,repeat,cols=12,slope=slope,terminal_slope=slope,iters=10)
            except (ValueError,AssertionError,TimeoutError,FloatingPointError,OverflowError) as ex:
                with (BASE/'rate-rejections.jsonl').open('a') as ff:ff.write(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),seed=seed,n=n,config=vals,error=type(ex).__name__))+'\n')
                continue
            finally:signal.alarm(0)
            depth=math.ceil(z['compute_visits']/k);packet=40*(1+(depth-1)/n)
            amp=n*brightness*PHOTON_PJ*(1-10**(-db/10))/SOA
            rr=rate(n,k,z['compute_visits'],z['terminal_visits'],z['weight_opt_pj'],z['terminal_opt_pj'],amp,packet,.8,.8+.3*(repeat-1))
            sr=rr['installed_with_separate_reservoirs'];bus=rr['shared_1ns_program_bus']
            row=dict(id=len(past),time=datetime.now(timezone.utc).isoformat(),parent=parent,objective=obj,n=n,cap=cap,slope=slope,seed=seed,
                     k=k,lanes=l,p=p,db=db,brightness=brightness,target=eta,terminal_repeat=repeat,source_teeth=z['active_weight_teeth'],
                     source_span_thz=(z['pump_span_slots']-1)*.025,raw_idler_span_thz=(z['raw_idler_span_slots']-1)*.025,
                     compute_visits=z['compute_visits'],terminal_visits=z['terminal_visits'],single=z['single_expected'],noisy_pair=z['pair_noisy'],
                     pair_det=z['pair_deterministic'],area_only_shared=z['same17_fj'],installed=sr['total_guides'],
                     fresh_W_1g=sr['tuned_long_return']['freshW_shared_terminal'],same17_1g=sr['tuned_long_return']['same17'],
                     same17_with_1ns_multi_trip=sr['one_ns_loop_multiple_trips']['same17'],
                     shared_bus_300_mdb=bus['loss_sensitivity']['0.3']['partial']['same17'] if bus['compute_bank']['feasible_no_time_overlap'] and bus['terminal_bank']['feasible_no_time_overlap'] else None,
                     gm_s_per_installed=sr['sustainable_gmac_s_per_installed_guide'])
            f.write(json.dumps(row,allow_nan=False)+'\n');past.append(row)
            if len(past)%15==1:
                by={}
                for q in past:
                    if q['noisy_pair']>.1:continue
                    key=f"{q['n']}-{q['slope']}"
                    if key not in by or q['same17_1g']<by[key]['same17_1g']:by[key]=q
                tmp=BASE/'rate-adaptive-summary.tmp';tmp.write_text(json.dumps(dict(updated=row['time'],trials=len(past),passing=by),allow_nan=False));tmp.replace(BASE/'rate-adaptive-summary.json')
if __name__=='__main__':main()
