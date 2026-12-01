"""Test orthogonal gain arms with a shared or separate pump on dense I/Q multipliers."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import random
import time
import numpy as np
from packed import HERE,Config,OPA,Chain,Front,Shutter,measure
from hybrid_gain import Hybrid

def main():
    deadline=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    file=HERE/'hybrid-trials.jsonl';i=0;pools={}
    if file.exists():
        for ln in file.open():
            a=json.loads(ln);i=max(i,a['i']+1)
            if 'score' in a:pools.setdefault(a['group'],[]).append(a)
    root=next(a for a in map(json.loads,(HERE.parent/'modes/adaptive-validation.jsonl').open()) if a.get('name')=='real-quadrature-256-2x64p4-twin-bank')
    while time.time()<deadline:
        rng=random.Random(4208321+i);n=[256,128,256,192,320,256][i%6];serial=(i//6)%2==1
        price=['optimistic','port-stress'][(i//12)%2];key=f'{n}-{serial}-{price}'
        elites=sorted(pools.get(key,[]),key=lambda a:a['score'])[:4];hold=bool(elites) and (i//24)%6==5
        if elites and (hold or rng.random()<.75):
            e=elites[0] if hold else rng.choice(elites)
            c=Config(**e['c']);f=Front(**e['f']);o=OPA(**e['o']);ch=Chain(**e['ch']);hy=Hybrid(**e['hy']);sh=Shutter(**e['sh']) if e['sh'] else None
            warm=e['warm']
        else:
            c=Config(**root['config']);f=Front(**root['front']);c=replace(c,teeth=n//(2*c.modes),
                    gain_db=24.,bright=rng.choice([45000,65000,90000]),model_fit='scalar',fit_samples=8,fit_rounds=1,
                    samples_per_tooth=5,slices=2,steps=3)
            f=replace(f,amplitude=.86,front_signal_tap=.8,front_nslices=3,front_walk_ps=.15)
            o=OPA(prefilter_kind='none',length_mm=16.5,reference_phase_rad=.025,return_gdd_ps2=.025,pump_excess_db=.14,
                  fit_depletion=1.,slices=5,steps_per_slice=4)
            ch=Chain(group=2,length_ratio=1.15,phase_step_rad=.006)
            hy=Hybrid(one_pump_in_series=serial);sh=Shutter(edge_ps=3.,pad_ps=2.5,insert_db=.5,length_mm=2.8);warm=4
            if price=='port-stress':
                hy=replace(hy,coupler_db=.65,phase_rms=.025,arm_delay_fs=26.,antiphase_error_rad=.018)
        if not hold:
            c=replace(c,gain_db=np.clip(c.gain_db+rng.gauss(0,.45),20.,29.),bright=np.clip(c.bright*np.exp(rng.gauss(0,.15)),24000,165000),
                      fit_target_db=np.clip(c.fit_target_db+rng.gauss(0,.09),.05,.8))
            f=replace(f,front_signal_tap=rng.choice([.55,.75,.9,1.]),amplitude=np.clip(f.amplitude+rng.gauss(0,.08),.55,1.35))
            o=replace(o,length_mm=np.clip(o.length_mm+rng.gauss(0,.6),8.,23.),pump_excess_db=np.clip(o.pump_excess_db+rng.gauss(0,.075),-.5,.9),
                      coupling=np.clip(o.coupling+rng.gauss(0,.045),.45,.9),fit_depletion=np.clip(o.fit_depletion+rng.gauss(0,.12),.5,1.8))
            if serial:
                ch=replace(ch,length_ratio=np.clip(ch.length_ratio+rng.gauss(0,.045),.98,1.38))
                hy=replace(hy,receive_power=np.clip(hy.receive_power+rng.gauss(0,.04),.30,.7))
            if rng.random()<.16:sh=None if sh else Shutter(edge_ps=3.,pad_ps=2.5,insert_db=.5,length_mm=2.8)
            if rng.random()<.13:warm=rng.choice([0,3,6])
        seed=357953+169*i;calls=96 if hold else 8;row=dict(i=i,group=key,c=asdict(c),f=asdict(f),o=asdict(o),ch=asdict(ch),
              hy=asdict(hy),sh=asdict(sh) if sh else None,warm=warm,seed=seed,calls=calls,phase='holdout' if hold else 'fit')
        try:
            with np.errstate(over='raise',invalid='raise'):r=measure(c,f,o,ch,sh,seed,calls,hybrid=hy,calibration_warmup=warm)
            a,b=r['stages'];area=r['occupied_optical_mm2']
            score=max(z['with_1V_gates_fj'] for z in (a,b))+190*max(0,a['entire_3T_rms']-.10)+130*max(0,b['entire_3T_rms']-.15)+5*max(0,-.1-min(z['min_local_gain_db'] for z in (a,b)))+.035*max(0,area-50)+.1*max(0,area-100)
            row.update(result=r,score=score);json.dumps(row,allow_nan=False)
            if not hold:pools.setdefault(key,[]).append(row)
        except (ValueError,ArithmeticError,KeyError) as ex:row['failed']=str(ex)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with file.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        i+=1
if __name__=='__main__':main()
