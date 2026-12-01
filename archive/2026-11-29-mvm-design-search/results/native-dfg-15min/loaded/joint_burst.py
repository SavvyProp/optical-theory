"""Long reuse and fresh-fill controls for the physically spliced 0.2 ps case."""
import datetime,json,time,sys
import study
from loaded_walkoff import WalkStage
from study import HERE,logrow
sys.path.insert(0,str(HERE.parent/'area'))
from registers import simulate
stop=datetime.datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
run=study.evaluate
def custom(*args,**kwargs):
    kwargs['reset']=refill
    return run(*args,**kwargs)
study.evaluate=custom
lane=int(sys.argv[1]);seed=(101,36117)[lane]
for refill,calls in [(96,96),(1,24),(24,96),(256,256)]:
 if time.time()>=stop:quit()
 WalkStage.walk=.2;WalkStage.slices=6;start=time.time()
 r=simulate(1088.,.989,seed,180000,.2,1.5,True,sl=.032,calls=calls,facet=40.,up=8,steps=4)
 r.update(walkoff_ps=.2,slices=6,elapsed_s=time.time()-start,finished_unix=time.time());logrow(r,f'joint-burst-{lane}.jsonl')
 print(calls,refill,r['pair_rms'],r['wall_fj_mac'],flush=True)
