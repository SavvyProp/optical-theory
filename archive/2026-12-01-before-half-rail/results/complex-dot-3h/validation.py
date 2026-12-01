"""Run prescribed held-out optical cascades in a separate, resumable queue."""
import json,subprocess,sys,time
from guide_search import HERE,OUT,save


def execute(job,workers,niceness=0):
    q=json.loads(job.read_text())
    if 'source' in q:d=json.loads((OUT/q['source']).read_text())['design']
    else:d=q['design']
    d={**d,**q.get('changes',{})}
    sim=dict(stages=2,calls=6,nodes=14,iterations=5,workers=workers,seed=239747)
    sim.update(q.get('simulation',{}))
    target=OUT/'validation'/job.name
    script='period_audit.py' if q.get('period_audit') else 'system_run.py'
    argv=[sys.executable,'-B',str(HERE/script),'--design',json.dumps(d),
          '--simulation',json.dumps(sim),'--out',str(target)]
    if niceness:argv=['nice','-n',str(niceness),*argv]
    process=subprocess.run(argv,text=True,capture_output=True)
    if process.returncode:save(target,dict(design=d,simulation=sim,error=process.stderr[-2200:]))


def next_panel(size):
    folder=OUT/'panels'/str(size)
    return next((p for p in sorted(folder.glob('*.json')) if not (OUT/'validation'/p.name).exists()),None)


def run(workers):
    queue=OUT/'validation-queue';out=OUT/'validation'
    queue.mkdir(exist_ok=True);out.mkdir(exist_ok=True)
    while True:
        jobs=[p for p in sorted(queue.glob('*.json')) if not (out/p.name).exists()]
        if not jobs:
            timing=json.loads((OUT/'guide-progress.json').read_text())
            if timing['complete']:return
            time.sleep(4);continue
        execute(jobs[0],workers)


if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 4)
