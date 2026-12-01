"""Run held-out families serially on one logical core and journal task exits."""
import datetime,json,os,subprocess,sys,time
from pathlib import Path
HERE=Path(__file__).resolve().parent


def main():
    core=min(12,max(os.sched_getaffinity(0)));os.sched_setaffinity(0,{core});p=HERE/'validation-queue.jsonl'
    with p.open('a',buffering=1) as f:
        for task in sys.argv[1:]:
            cmd=[sys.executable,str(HERE/(task+'.py'))];t=time.time();stamp=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
            f.write(json.dumps(dict(task=task,core=core,start=stamp()))+'\n');proc=subprocess.run(cmd,cwd=HERE)
            f.write(json.dumps(dict(task=task,core=core,end=stamp(),status=proc.returncode,wall_seconds=time.time()-t))+'\n')
if __name__=='__main__':main()
