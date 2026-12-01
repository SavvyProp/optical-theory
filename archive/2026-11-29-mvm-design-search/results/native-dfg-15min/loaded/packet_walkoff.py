"""Twenty-four-use resident pump at the matched 180k archive brightness."""
import datetime,itertools,json,time,sys
from loaded_walkoff import WalkStage
from study import HERE,evaluate,logrow
stop=datetime.datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
lane=int(sys.argv[1])
for tau,br,seed in itertools.product(([.0,.2,.4,.6],[.1,.3,.5,.55])[lane],(180000,130000),(101,36117)):
 if time.time()>=stop:quit()
 start=time.time();WalkStage.walk=tau;WalkStage.slices=6
 r=evaluate(4,29.,br,.032,seed,24,3,8,.989,.8,8,4,.10,1088.,1,1.,40.,.10,1,.01,24,.2,40.,.05)
 r.update(walkoff_ps=tau,slices=6,elapsed_s=time.time()-start,finished_unix=time.time());logrow(r,f'24-use-walkoff-{lane}.jsonl')
 print(tau,br,seed,r['pair_rms'],r['wall_fj_mac'],flush=True)
