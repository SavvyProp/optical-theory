"""Evolve the output supply of an array of independent dense stationary multipliers."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import random
import time
import numpy as np
from replicas import HERE,Carrier,Selector,setup,measure

NOMINAL=Carrier(eta=.60,transparency_mw=12.,henry=1.5)
def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    out=HERE/'replica-trials.jsonl';i=0;pools={}
    if out.exists():
        for ln in out.open():
            a=json.loads(ln);i=max(i,a['i']+1)
            if 'score' in a:pools.setdefault(a['group'],[]).append(a)
    while time.time()<end:
        rng=random.Random(3876511+i);n=[128,128,192,256][i%4];copies=[1,2,4,2][(i//4)%4]
        regime=['pulsed','device-cw','loss-proxy','optimistic'][(i//16)%4]
        group=f'{n}-{copies}-{regime}';elite=sorted(pools.get(group,[]),key=lambda a:a['score'])[:3];ref=bool(elite) and i//64%4==3
        if elite and (ref or rng.random()<.75):
            a=elite[0] if ref else rng.choice(elite);h,L,F,g,pitch=a['site'];q=Carrier(**a['carrier']);sel=Selector(**a['selector']);opt=a['opts'].copy()
        else:
            h=rng.choice([2,2,4]);F=n//h;L=rng.choice([1,2,4,8]);g=rng.choice([k for k in [1,2,4] if L%k==0]);pitch=25.
            q=replace(NOMINAL,group=rng.choice([1,2]),cw=regime=='device-cw',rise_ns=rng.choice([.18,.35,.6]),lifetime_ns=rng.choice([1.143,1.5,2.]))
            if regime=='optimistic':q=replace(q,eta=.75,transparency_mw=4.,henry=.6,ase_equiv_thz=2.)
            sel=Selector(copies=copies);opt=dict(bright=rng.choice([45000,60000,90000,120000,180000]),fit_steps=4,slices=3,
                    gain_db=rng.choice([22.,24.,26.,28.]),sat_pj=rng.choice([2.,4.,8.,14.,25.]),trim_db=.25,cap_db=31.,nsp=1.6)
            if regime=='loss-proxy':sel=replace(sel,crossing_loss_db=.8,isolation_db=28.,edge_ps=10.,length_mm=5.5)
        if not ref:
            if rng.random()<.24:
                L=rng.choice([1,2,4,8]);g=rng.choice([k for k in [1,2,4] if L%k==0])
            opt.update(sat_pj=np.clip(opt['sat_pj']*np.exp(rng.gauss(0,.21)),1.3,40.),
                       gain_db=np.clip(opt['gain_db']+rng.gauss(0,.6),18.5,29.8),trim_db=np.clip(opt['trim_db']+rng.gauss(0,.12),.02,1.2),
                       bright=np.clip(opt['bright']*np.exp(rng.gauss(0,.2)),24000,220000))
        seed=371909+181*i;calls=96 if ref else 5
        row=dict(i=i,group=group,site=[h,L,F,g,pitch],carrier=asdict(q),selector=asdict(sel),opts=opt,seed=seed,rounds_per_copy=calls,
                 phase='holdout' if ref else 'fit')
        try:
            c,geo=setup(h,L,F,g,pitch,'port-proxy' if regime=='loss-proxy' else 'locked',opts=opt)
            with np.errstate(over='raise',invalid='raise'):r=measure(c,geo,q,sel,seed,calls)
            a,b=r['layers'];area=r['occupied_optical_mm2']
            score=max(z['including_bias_and_1V_gates_fj'] for z in (a,b))+165*max(0,a['aggregate_with_offslot_bound_rms']-.1)+115*max(0,b['aggregate_with_offslot_bound_rms']-.15)+5*max(0,-.1-min(z['min_local_gain_db'] for z in (a,b)))+.035*max(0,area-50)+.07*max(0,area-100)+.01*max(0,a['peak_junction_mA']-250)
            row.update(result=r,score=score);json.dumps(row,allow_nan=False)
            if not ref:pools.setdefault(group,[]).append(row)
        except (ValueError,ArithmeticError,KeyError) as exc:row['failed']=str(exc)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        i+=1
if __name__=='__main__':main()
