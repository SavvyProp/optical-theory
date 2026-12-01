"""Compare a physically dispersion-compensated external fiber with its uncompensated control."""
from dataclasses import replace,asdict
from datetime import datetime,timezone
import json
import random
import time
import numpy as np
from edf import HERE,Er,setup,run

def main():
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    out=HERE/'compensated.jsonl';i=0;pools={}
    if out.exists():
        for line in out.open():
            row=json.loads(line);i=max(i,row['i']+1)
            if 'score' in row:pools.setdefault(row['group'],[]).append(row)
    while time.time()<end:
        rng=random.Random(291813+i);seed=769921+173*i
        n=[128,128,192,256][(i//4)%4];split=['fiber-only','compensated','compensated','device-stress'][i%4]
        group=f'{n}-{split}';elite=sorted(pools.get(group,[]),key=lambda x:x['score'])[:3]
        reference=bool(elite) and i//16%5==4
        if elite and (reference or rng.random()<.65):
            a=elite[0] if reference else rng.choice(elite);h,L,F,g,pitch=a['site'];opt=a['opts'].copy();q=Er(**a['setting'])
        else:
            h=2;L=rng.choice([2,4,8]);F=n//h;g=rng.choice([1,2]);pitch=25.
            q=Er(grouped=2,facet_each_db=.85,psr_each_db=.45,fiber_m=20.,target_bias_db=.13)
            opt=dict(bright=rng.choice([45000,60000,90000,120000,180000]),fit_steps=5,output_shutter_ps=1.5,
                    erbium_shutter_margin_ps=1.5,physical_final_return=True,fit_guard=0)
            if split=='device-stress':q=replace(q,laser_to_pump=.25,facet_each_db=1.25,nf_db=6.,residual_rotation_rad=.03)
        if not reference:
            if rng.random()<.31:L=rng.choice([2,4,8]);g=rng.choice([1,2,4] if L>=4 else [1,2])
            if rng.random()<.32:opt['bright']=rng.choice([36000,45000,60000,90000,120000,180000])
            q=replace(q,pump_optical_mw=rng.choice([11.,14.,18.,24.,30.,36.]),target_bias_db=np.clip(q.target_bias_db+rng.gauss(0,.10),-.2,.55))
            if split!='fiber-only':
                q=replace(q,compensation_gdd_ps2=-q.beta2_ps2_m*q.fiber_m*rng.uniform(.94,1.06),
                          compensation_loss_db=rng.choice([.25,.5,.9]),compensation_beta3_ps3=rng.choice([-.002,0.,.002]))
        calls=96 if reference else 8
        row=dict(group=group,i=i,site=[h,L,F,g,pitch],opts=opt,setting=asdict(q),phase='validation' if reference else 'search',seed=seed,calls=calls)
        try:
            c,lay=setup(h,L,F,g,pitch,'port-proxy' if split=='device-stress' else 'locked',opts=opt)
            c['device_seed']=830419+seed%10711
            with np.errstate(over='raise',invalid='raise'):a=run(c,lay,q,seed,calls)
            s,t=a['layers'];energy=max(z['including_1V_gates_fj'] for z in (s,t));gain=min(z['min_local_gain_db'] for z in (s,t))
            score=energy+170*max(0,s['full_rms']-.10)+115*max(0,t['full_rms']-.15)+4*max(0,-.1-gain)+.035*max(0,a['total_occupied_pic_mm2']-50.)
            row.update(score=score,result=a);json.dumps(row,allow_nan=False)
            if not reference:pools.setdefault(group,[]).append(row)
        except (ValueError,ArithmeticError) as exc:row.update(failed=str(exc))
        row['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        i+=1
if __name__=='__main__':main()
