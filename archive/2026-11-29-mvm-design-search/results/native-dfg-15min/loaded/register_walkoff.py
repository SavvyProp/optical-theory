"""Joint finite branch registration, high-pump GVM, pump return and loaded gain."""
import datetime,itertools,json,sys,time
from loaded_walkoff import WalkStage
from study import HERE,logrow
sys.path.insert(0,str(HERE.parent/'area'))
from registers import simulate
stop=datetime.datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
lane=int(sys.argv[1])
for e,sl,call in [(0.2,.032,24),(0.,.032,24),(.2,.008,24),(.2,.032,96)]:
 for walk,seed in itertools.product(([.0,.2,.4],[.1,.3,.5])[lane],(101,36117)):
    if time.time()>=stop:quit()
    start=time.time();WalkStage.walk=walk;WalkStage.slices=6
    r=simulate(1088.,.989,seed,180000,e,1.5,True,sl=sl,calls=call,facet=40.,up=8,steps=4)
    r.update(walkoff_ps=walk,slices=6,elapsed_s=time.time()-start,finished_unix=time.time());logrow(r,f'register-walkoff-{lane}.jsonl')
    print(walk,e,sl,seed,call,r['pair_rms'],r['wall_fj_mac'],flush=True)
