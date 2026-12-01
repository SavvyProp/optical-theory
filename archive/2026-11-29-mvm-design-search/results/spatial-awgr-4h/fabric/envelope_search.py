"""Test comb packet windows, finite emission, SOA and conditional energy together."""
import argparse,datetime,json,math,time,random,warnings,gzip
from pathlib import Path
import numpy as np
from stationary_run import setup
from banked_star import replay
from native_window import power_condition
HERE=Path(__file__).resolve().parent
CASES={'small':[(2,2,48,1,25.),(2,2,64,1,25.),(2,4,64,2,25.),(4,1,32,1,25.),(2,3,72,3,25.)],
       'wide':[(2,2,80,1,25.),(2,3,96,1,25.),(2,4,128,2,25.),(3,2,64,2,25.),(2,2,112,1,25.),(3,2,96,2,25.),(1,6,180,2,18.),(2,4,160,2,20.)]}
def run():
    ap=argparse.ArgumentParser();ap.add_argument('--name',required=True);ap.add_argument('--scope',default='small');ap.add_argument('--seed',type=int,default=366741);ap.add_argument('--calls',type=int,default=8);a=ap.parse_args();rg=random.Random(a.seed)
    out=HERE/(a.name+'.jsonl.gz');dst=HERE/(a.name+'-state.json');old=json.load(dst.open()) if dst.exists() else {};bests=old.get('best',{});k=old.get('trials',0)
    end=datetime.datetime.fromisoformat(json.load((HERE.parent/'campaign.json').open())['deadline_utc']).timestamp()
    fixed=lambda f:list(range(1,f+1))
    while time.time()<end:
        dim=CASES[a.scope][k%len(CASES[a.scope])];tag=','.join(map(str,dim));pool=bests.get(tag,[]);prior=rg.choice(pool)['design'] if pool and rg.random()<.77 else {}
        axes=dict(native_window_ps=[0.,.75,1.25,2.0,3.,4.,6.],native_window_floor=[.25,.4,.55,.7],shape_output_shutter=[True,False],
             fit_guard=[0,2,4,8],fit_steps=[2,4,7,10],fit_reg=[.02,.04,.08,.12],band_pad=[8.,14.,22.,30.],band_order=[3,5,7],
             output_shutter_ps=[.25,.5,.75,1.2],chirp=[0.,.13,.37],gain_db=[25.,26.5,28.,29.5],trim_db=[.1,.25,.4],sat_pj=[60.,100.,160.],
             model_fit=[0,1,1],model_probes=[24,32],model_target_db=[.15,.25],bright=[130000.,180000.,250000.],edge_ps=[.8,1.5,2.5])
        design={n:(prior[n] if n in prior and rg.random()<.74 else rg.choice(vals)) for n,vals in axes.items()}
        if k<len(CASES[a.scope]):design.update(native_window_ps=2.,native_window_floor=.4,shape_output_shutter=True,fit_guard=4,fit_steps=5,fit_reg=.035,band_pad=12.,band_order=5,
             output_shutter_ps=.45,chirp=.13,gain_db=27.,trim_db=.25,sat_pj=100.,model_fit=1,model_probes=32,model_target_db=.2,bright=180000.,edge_ps=1.5)
        sd=rg.randrange(50001,2**28);stats=dict(trial=k,dim=tag,seed=sd,design=design)
        try:
            c,g=setup(*dim,'locked',opts=dict(design,adaptive_rk=True,check_pump_window=True,device_seed=13007+k%3,retime_extracted_guides=True,as_built_common_fs=2.,static_group_delay_trim_fs=.5))
            if c['native_window_ps']*c['pitch']>=450:raise ValueError('Unable to fit this edge inside the native pulse.')
            if 2*dim[2]-1+2*c['fit_guard']>516 or (2*dim[2]-2+2*c['fit_guard'])*dim[4]>6500:raise ValueError('Pump tooth or span budget exceeded.')
            with warnings.catch_warnings(),np.errstate(over='raise',invalid='raise'):
                warnings.simplefilter('ignore',RuntimeWarning);r=replay(c,sd,a.calls,1)
            json.dumps(r,allow_nan=False);s1,s2=r['layers'];y=[l['full_rms'] for l in (s1,s2)];mj=min(l['min_local_gain_db'] for l in (s1,s2));e=max(l['reused_core_fj'] for l in (s1,s2))
            sc=e+170*max(0,y[0]-.075)+120*max(0,y[1]-.115)+9*max(0,-.10-mj)+.15/power_condition(c)
            stats.update(geometry=g,result=r,score=sc);q=dict(trial=k,design=design,errors=y,min_gain=mj,core=e,score=sc)
            pool=sorted([*pool,q],key=lambda v:v['score'])[:8];bests[tag]=pool
        except (ValueError,ArithmeticError) as exc:stats['rejected']=str(exc)
        stats['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        with gzip.open(out,'at',compresslevel=2) as f:f.write(json.dumps(stats,separators=(',',':'),allow_nan=False)+'\n')
        k+=1;tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=k,best=bests,updated=stats['utc']),separators=(',',':'))+'\n');tmp.replace(dst)
if __name__=='__main__':run()
