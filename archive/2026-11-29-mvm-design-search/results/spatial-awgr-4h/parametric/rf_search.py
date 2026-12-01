"""Co-optimize a measured-scale traveling-wave drive, optical tooth code and register schedule."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import argparse
import json
import time
import random
import numpy as np
from rf_drive import HERE, OPA, Electrode, setup, platform, measure

def evaluate(s,seed,calls,fresh=False):
    q=Electrode(**s['electrode']);h,L,F,g,pitch=s['site'];o=OPA(**s['opa']);d=s['d']
    c,geo=setup(h,L,F,g,pitch,'locked',gate=q.length,clock=s['clock'],streams=s['streams'],opts=s['opt'])
    z=platform(q,c,geo)
    if not z['schedule_margin_ok']:raise ValueError('Insufficient dark guard for the physical RF waveform.')
    if geo['physical_delay_mm_per_guide']<q.length*(q.nopt/2.2-1.):raise ValueError('Insufficient lap length for the EO section.')
    lap=max(0.,q.length-1.9)*q.prop_db_cm/10
    for k in ('lap_db','idler_db','last_signal_return_db','last_idler_return_db'):c[k]+=lap
    iso=z['conservative_plateau_isolation_db']
    c.update(port_db=c['port_db']+z['extra_port_loss_db'],edge_ps=z['edge_ps'],output_shutter_ps=z['edge_ps'],
          restorer_read_margin_ps=max(1.8,z['edge_ps']/2),reset_db=min(c['reset_db'],iso),
          output_shutter_er_db=min(c['output_shutter_er_db'],iso),read_extinction_db=iso)
    z=platform(q,c,geo);r=measure(c,geo,o,None,d,s['edge'],seed,calls,fit=s['fit'],fresh=fresh)
    for x in r['layers']:x['including_RF_driver_fj']=(x['weight_pump_pj']+x['restoration_pj']+z['driver_wall_pj_vector'])*1000/r['n']**2
    area=r['occupied_optical_mm2']+z['deskew_area_mm2'];a,b=r['layers']
    score=max(x['including_RF_driver_fj'] for x in (a,b))+180*max(0,a['whole_record_rms']-.10)+130*max(0,b['whole_record_rms']-.15)+5*max(0,-.1-min(t['min_local_gain_db'] for t in (a,b)))+.06*max(0,area-100)
    return dict(result=r,score=score,driver=z,combined_occupied_mm2=area)
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',default='rf-search');p.add_argument('--holdout',action='store_true');p.add_argument('--limits',default=120,type=int);a=p.parse_args()
    training=HERE/(a.name+'.jsonl');out=HERE/(a.name+'-heldout.jsonl') if a.holdout else training
    done={z['i'] for z in map(json.loads,out.open())} if out.exists() else set()
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    base=json.loads((HERE/'pilot-stationary-edge-settings.json').read_text())['cases']['0'];pool=[]
    if training.exists():pool=[r for r in map(json.loads,training.open()) if 'score' in r]
    if a.holdout:
        fixed=HERE/(a.name+'-fixed.json')
        if not fixed.exists():fixed.write_text(json.dumps(min(pool,key=lambda x:x['score'])['setting'],indent=1)+'\n')
        chosen=json.loads(fixed.read_text())
    for i in range(a.limits):
        if time.time()>=end:break
        if i in done:continue
        rng=random.Random(170177+i);seed=(823741 if a.holdout else 500933)+113*i
        if a.holdout:s=chosen
        elif i<8 or not pool or rng.random()<.56:
            h=2;d=rng.choice([64,64,96]);L=rng.choice([2,4]);pitch=rng.choice([12.5,20.,25.]);F=d+rng.choice([8,12,16])
            q=Electrode(length=rng.choice([7.,9.,11.]),group=rng.choice([1,2]),vpi_length=23.,skin=.26,
                        desired_ramp=rng.choice([3.2,4.5]),prop_db_cm=rng.choice([.08,.15]),ridge=.024)
            c=dict(base['opts']);c.update(gain_db=rng.uniform(25.,29.3),bright=rng.choice([48000,70000,90000]),fit_guard=2)
            s=dict(site=[h,L,F,rng.choice([1,2]),pitch],d=d,electrode=asdict(q),clock=(320. if pitch==12.5 else 240.),streams=2,
                   opt=c,opa=base['o'].copy(),fit=8,edge=rng.choice([2.,3.,4.5]))
        else:
            s=json.loads(json.dumps(rng.choice(sorted(pool,key=lambda r:r['score'])[:3])['setting']))
            s['opt'].update(bright=s['opt']['bright']*rng.uniform(.82,1.21),gain_db=np.clip(s['opt']['gain_db']+rng.gauss(0,.35),23.,30.))
            s['opa']['pump_excess_db']+=rng.gauss(0,.09);s['edge']=np.clip(s['edge']+rng.gauss(0,.5),1.,7.)
        row=dict(i=i,setting=s,seed=seed,minimum_optical_source_ledger='segmented electrode; 65% wall efficiency and finite loss; no programmed source generation included')
        try:
            with np.errstate(over='raise',invalid='raise'):row.update(evaluate(s,seed,(96 if i%2==0 else 12) if a.holdout else 8,a.holdout and i%2==1))
            json.dumps(row,allow_nan=False)
            if not a.holdout:pool.append(row)
        except (ValueError,ArithmeticError) as ex:row['failure']=str(ex)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
