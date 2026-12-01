"""Execute pending explicit whole-array trials with bounded process concurrency."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import contextlib
from datetime import datetime
import fcntl
import json
import os
import re
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SESS = HERE/'replay'

def timed_parent_deadline():
    """Only the original timed study stops admitting work at its deadline.

    New manual reproductions and queues started after the original session are
    independent. This also covers queues waiting on another optical experiment.
    """
    pid=os.getppid()
    proc=Path('/proc')
    if 'system_queue.py' not in (proc/str(pid)/'cmdline').read_text():return None
    timing=json.loads((HERE/'guide-progress.json').read_text())
    begin=datetime.fromisoformat(timing['started_utc']).timestamp()
    end=begin+timing['requested_seconds']
    boot=int(next(s.split()[1] for s in (proc/'stat').read_text().splitlines() if s.startswith('btime ')))
    while pid>1:
        info=(proc/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
        opened=boot+int(info[19])/os.sysconf('SC_CLK_TCK')
        if begin<=opened<=end:return end
        pid=int(info[1])
    return None

@contextlib.contextmanager
def worker_slots(count,label):
    """Share ten CPU lanes among the independent validation queues."""
    import tempfile
    from contextlib import ExitStack
    directory=Path(tempfile.gettempdir())/'optical-rows-per-step-2h-cpu'
    directory.mkdir(exist_ok=True)
    if count>10:raise ValueError("The validation bank has ten CPU lanes.")
    with ExitStack() as stack:
        files=[stack.enter_context((directory/str(j)).open('a')) for j in range(10)]
        # Admit one reservation at a time so short pilot jobs cannot repeatedly
        # take a newly released lane ahead of a waiting four-worker holdout.
        with (directory/'dispatch').open('a') as dispatcher:
            fcntl.flock(dispatcher,fcntl.LOCK_EX)
            while True:
                got=[]
                for f in files:
                    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:continue
                    got.append(f)
                    if len(got)==count:break
                if len(got)==count:break
                for f in got:fcntl.flock(f,fcntl.LOCK_UN)
                time.sleep(.6)
            for f in got:
                f.seek(0);f.truncate()
                f.write(label+'\n');f.flush()
        yield

def submit(path, workers):
    dest = SESS/'results'/path.name
    if dest.exists():
        return
    proc = subprocess.run([sys.executable, '-B',str(HERE/'system_replay.py'),str(path),str(dest),
                           '--workers',str(workers)], capture_output=True,text=True)
    entry = dict(name=path.stem, exit=proc.returncode, unix=time.time())
    if proc.returncode:
        entry['failure'] = proc.stderr[-1800:]
    else:
        record=json.loads(dest.read_text())
        entry.update(fj=record['mean_total_fj'],errors=[record['one_stage_rms'],record['two_stage_rms']],
                     gain=record['worst_local_gain_db'])
    with (SESS/'events.jsonl').open('a') as f:
        f.write(json.dumps(entry)+'\n')
    print(json.dumps(entry),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('pattern',nargs='+')
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--jobs',type=int,default=2)
    args=p.parse_args()
    files=sorted(set(f for pattern in args.pattern for f in (SESS/'settings').glob(pattern)),
                 key=lambda path:(int(re.match(r"\d+",path.name)[0]),path.name))
    with ThreadPoolExecutor(args.jobs) as ex:
        list(ex.map(lambda path: submit(path,args.workers), files))
