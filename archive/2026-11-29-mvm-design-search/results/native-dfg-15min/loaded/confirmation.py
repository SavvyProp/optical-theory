"""Matched high-resolution measurements with a realistic same-band native port."""
import itertools,time,json,sys,datetime
from study import HERE,evaluate,logrow
lane=int(sys.argv[1])
stop=datetime.datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
B=[2,4,8][lane]
period={2:2500,4:1200,8:1000}[B]
loss={2:2.10,4:1.08,8:.923}[B]
out=f'confirm-{B}.jsonl'
def run(seed=101,db=29,br=130000,u=.8,up=8,steps=4,calls=24,reset=24,op=1.,isol=40.,phase=.10,comp=1,jitter=.01,sl=.032,margin=.10,label='physical'):
    if time.time()>stop:sys.exit(0)
    start=time.time()
    row=evaluate(B,db,br,sl,seed,calls,3,up,loss,u,8,steps,margin,period,1,op,isol,phase,comp,jitter,reset)
    row.update(label=label,amp_margin_db=margin,finished_unix=time.time(),elapsed_s=time.time()-start)
    logrow(row,out)
    print(row['label'],B,db,br,seed,calls,round(row['pair_rms'],4),[round(i,2) for i in row['wall_fj_mac']],flush=True)
for seed in (101,36117):run(seed=seed)
for seed in (101,36117):run(seed=seed,up=4,steps=2,op=0,isol=300,phase=0,jitter=0,label='fine-grid-control')
for seed in (101,36117):run(seed=seed,up=12,steps=8,label='sampling-convergence')
for seed in (101,36117):run(seed=seed,calls=96,reset=24,label='four-24-call-fills')
for seed in (101,36117):run(seed=seed,calls=96,reset=96,label='one-96-call-fill')
for seed in (101,36117):run(seed=seed,sl=.008,label='reference-slope')
for seed in (9026,9283):run(seed=seed,label='blind-extra-matrix-pair')
for seed in (101,36117):run(seed=seed,comp=0,label='no-bleed-compensation')
for isolate,phase,jitter in [(40.,.5,.02),(35.,.5,.02),(45.,.5,.02),(30.,.5,.02),(50.,.5,.02),(40.,1.,.08)]:
    run(isol=isolate,phase=phase,jitter=jitter,label='mode-isolation-and-phase')
for db,br,u in itertools.product((28,28.5,29,29.25),(100000,115000,145000,165000),(.7,.76,.8,.84)):
    run(db=db,br=br,u=u,up=4,steps=2,label='loaded-physical-grid')
