"""Freeze W-independent optimized PBS phase programs and test new matrices/devices."""
from pathlib import Path
import argparse,datetime,json
from bank_holdouts import setup
from banked_star import replay
HERE=Path(__file__).resolve().parent

def run():
    p=argparse.ArgumentParser();p.add_argument('--name',default='reflect-promoted');p.add_argument('--calls',type=int,default=36);p.add_argument('--model',type=int,default=1);a=p.parse_args();dest=HERE/(a.name+'.jsonl')
    frozen=HERE/(a.name+'-phase-freeze.json')
    if frozen.exists():bests=json.loads(frozen.read_text())
    else:
        bests={}; 
        for n in ['junction-phase-search','junction-phase-large']:
            bests.update(json.load((HERE/(n+'-state.json')).open())['best'])
        frozen.write_text(json.dumps(bests,separators=(',',':'))+'\n')
    done={tuple(q['index']) for l in dest.open() for q in [json.loads(l)]} if dest.exists() else set()
    for seed in [423851,653963]:
        for name in ['two-64','one-128','two-128','two-64-compact','one-64']:
            for er,pf in [(20.,'reflective-center'),(15.,'reflective-center'),(32.,'reflective-target')]:
                key=(seed,name,er,pf)
                if key in done:continue
                q=bests.get(f'{name}-g2-e{er:g}')
                if not q:continue
                c,geo=setup(name,pf);c.update(junction_phase_style='specified',junction_static_s=q['phase_s'],junction_static_i=q['phase_i'],junction_er_s_db=er,junction_er_i_db=er,
                        carry_native_tails=True,output_shutter_er_db=30.,gain_db=28.,model_fit=a.model,model_probes=64,model_target_db=.18,
                        model_step=.75,adaptive_rk=True,device_seed=137711+seed%11003)
                row=dict(index=key,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),geometry=geo,training_weak_cond=q['condition'])
                try:r=replay(c,seed,a.calls,1);json.dumps(r,allow_nan=False);row['result']=r
                except (ValueError,ArithmeticError) as e:row['rejected']=str(e)
                with dest.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                print(key,'ok' if 'result' in row else row['rejected'],flush=True)
if __name__=='__main__':run()
