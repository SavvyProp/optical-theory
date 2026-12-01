"""Start or resume a timed search in its own results directory."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE=Path(__file__).resolve().parent


def seed_presets(out):
    proposals=out/'proposals'
    proposals.mkdir(exist_ok=True)
    for size in (512,1024):
        for index,source in enumerate((HERE/f'design-{size}.json',HERE/f'design-{size}-passive.json')):
            target=proposals/f'{size}-{index:04}.json'
            if source.exists() and not target.exists():
                data=json.loads(source.read_text())
                target.write_text(json.dumps(dict(design=data.get('design',data)),indent=1)+'\n')


def launch(out,seconds,workers,seed):
    out=out.resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'campaign.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit(f'A campaign already owns {out}.')
    state=out/'guide-progress.json'
    if state.exists():
        previous=json.loads(state.read_text())
        if previous['complete'] and previous['active_seconds']>=seconds:
            print(f'The timed search in {out} is complete.')
            return
    if seed and not list((out/'systems').glob('*.json')):seed_presets(out)
    env={**os.environ,'OPTICAL_MVM_RESULTS':str(out),'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    python=[sys.executable,'-B']
    specs={'guides':['guide_search.py','--seconds',str(seconds),'--out',str(out)],
           'amplifiers':['amp_search.py'],
           '512':['search.py','512','--workers',str(workers)],
           '1024':['search.py','1024','--workers',str(workers)],
           'validation':['validation.py',str(workers)]}
    def start(name):
        script,*args=specs[name]
        return subprocess.Popen([*python,str(HERE/script),*args],env=env,start_new_session=True)
    processes={'guides':start('guides')};retries={name:0 for name in specs}
    def terminate(signum,frame):raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,terminate)
    try:
        while not state.exists():
            if processes['guides'].poll() is not None:raise RuntimeError('The guide search exited before its first checkpoint.')
            time.sleep(.25)
        for name in specs:
            if name!='guides':processes[name]=start(name)
        while processes:
            for name,process in list(processes.items()):
                code=process.poll()
                if code is None:continue
                if code==0:del processes[name];continue
                if retries[name]>=3:raise RuntimeError(f'{name} exited with code {code} after three restarts.')
                retries[name]+=1;processes[name]=start(name)
            if processes:time.sleep(1)
        subprocess.run([*python,str(HERE/'report.py')],env=env,check=True)
    finally:
        for process in processes.values():
            if process.poll() is None:os.killpg(process.pid,signal.SIGTERM)
        for process in processes.values():process.wait()
        lock.close()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',required=True,type=Path,help='Directory for new results or a prior unfinished run.')
    timing=p.add_mutually_exclusive_group()
    timing.add_argument('--hours',type=float,default=3.)
    timing.add_argument('--seconds',type=float)
    p.add_argument('--workers-per-size',type=int,default=3)
    p.add_argument('--no-presets',action='store_true',help='Start with the original baseline circuits.')
    a=p.parse_args();seconds=a.seconds if a.seconds is not None else a.hours*3600
    if seconds<=0 or a.workers_per_size<1:p.error('Duration and worker count must be positive.')
    launch(a.output,seconds,a.workers_per_size,not a.no_presets)
