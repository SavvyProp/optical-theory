"""Search and periodically replay paired-polarization egresses across noise regimes."""
from dataclasses import asdict, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time
import traceback
import warnings

from dual import Config, Polarization, HERE, run

campaign = json.loads((HERE.parent/'campaign.json').read_text())
end = datetime.fromisoformat(campaign['deadline_utc']).timestamp()

def options(i, rng, base, elite):
    width = rng.choice([64,96,128,128,192,256])
    ref = rng.choice(list(base.values()))
    p = rng.choice([2,4,4,8])
    # 64 and 128 keep matched comparisons to the earlier pilots in the schedule.
    if i<8:
        width = [64,128][i%2]
        ref = base['pilot-'+str(width)]
        p = ref['parallel']
    regime = ['low-loss','device-noise','high-return-loss','archive-slope','fresh'][i%5]
    kwargs = dict(modes=2,teeth=width//2,parallel=p,route=rng.choice(['travel','travel','block']),
                  guard_fit=1.,terminal_fit=1.,reads=(1 if regime=='fresh' else 96),
                  nsp=(1.75 if regime=='device-noise' else 1.),
                  slope=(.008 if regime=='archive-slope' else .032),
                  pump_lap_db=(4.5 if regime=='high-return-loss' else 1.08),
                  trim_db=rng.choice([.4,.5,.65,.8]),bright=rng.choice([180000,240000,300000]),
                  slot_ps=rng.choice([110.,140.,160.]),gate_mm=1.9,pitch_mm=.035,
                  gain_db=rng.uniform(25.,29.),samples_per_tooth=4,min_samples=96,
                  ret_jitter=.01,walk_ps=.15,idler_walk_ps=.05,slices=2)
    c = Config(**(ref|kwargs))
    pol = Polarization(psr_loss_db=rng.choice([.25,.55,.75]),
                       differential_delay_fs=rng.choice([10.,20.,60.,120.]),
                       polarization_gain_db=rng.choice([.5,.9,1.4]),
                       henry_factor=rng.choice([0.,1.,2.]))
    key = str(width)+'-'+regime
    phase = 'explore'
    if key in elite and rng.random()<.64:
        best = elite[key]
        c,pol = Config(**best['c']), Polarization(**best['pol'])
        if i%7==0:
            phase='holdout'
        else:
            phase='retune'
            c=replace(c, gain_db=min(29.4,max(23.,c.gain_db+rng.gauss(0,.7))),
                      trim_db=min(1.2,max(0.,c.trim_db+rng.gauss(0,.12))),
                      terminal_roll=min(6.,max(1.25,c.terminal_roll+rng.gauss(0,.4))),
                      bright=rng.choice([c.bright,180000,240000,300000]))
    return c,pol,regime,key,phase

def main():
    state=HERE/'status.json'; log=HERE/'trials.jsonl'
    old=json.loads(state.read_text()) if state.exists() else {}
    i=old.get('trials',0); elite=old.get('elite',{})
    base=json.loads((HERE.parent/'modes/frozen-pilot.json').read_text())
    with log.open('a',buffering=1) as fp:
        while time.time()<end:
            rng=random.Random(409913+i)
            c,pol,regime,key,phase=options(i,rng,base,elite)
            calls=(96 if phase=='holdout' and c.reads>1 else 12 if phase=='holdout' else 5)
            if c.reads==1:calls=min(calls,12)
            kind='orthogonal' if phase=='holdout' and i%3==0 else 'dense'
            start=time.time()
            row=dict(index=i,phase=phase,regime=regime,kind=kind)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    row.update(run(c,pol,4840001+i*37,calls,1,kind))
                a,b=row['stages']
                score=a['fj_mac']+200*max(a['full_rms']-.1,b['full_rms']-.15,0)+3*max(0,-.09-min(a['min_local_gain_db'],b['min_local_gain_db']))
                if phase!='holdout' and (key not in elite or score<elite[key]['score']):
                    elite[key]=dict(index=i,score=score,c=asdict(c),pol=asdict(pol),metrics=[{k:x[k] for k in ('fj_mac','full_rms','min_local_gain_db')} for x in (a,b)])
            except (ValueError,FloatingPointError,KeyError) as e:
                row.update(failed=str(e),config=asdict(c),polarization=asdict(pol))
            row['elapsed_s']=time.time()-start;row['finished_utc']=datetime.now(timezone.utc).isoformat()
            fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            i+=1
            status=dict(trials=i,updated_utc=row['finished_utc'],completed=time.time()>=end,elite=elite)
            swap=state.with_suffix('.tmp');swap.write_text(json.dumps(status));swap.replace(state)
if __name__=='__main__': main()
