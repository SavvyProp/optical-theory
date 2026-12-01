"""Evaluate candidate proposals submitted to the full 1024-coordinate optical replay."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback

from system import System, evaluate, save, HERE

def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=7);p.add_argument('--queue',default='queue');p.add_argument('--seconds',type=float,default=3600);p.add_argument('--deadline',type=float);p.add_argument('--drain',action='store_true');a=p.parse_args()
    q=HERE/a.queue;q.mkdir(exist_ok=True);out=HERE/'qualification'
    limit=a.deadline or time.time()+a.seconds
    log=out/(a.queue+'-history.jsonl')
    while time.time()<limit:
        pending=sorted(x for x in q.glob('*.json') if not (out/x.name).exists())
        if not pending:
            if a.drain: break
            time.sleep(3);continue
        cfgfile=pending[0];cfg=json.loads(cfgfile.read_text());tick=time.time()
        hold=out/(cfgfile.stem+'.handoff.npz')
        try:
            row=evaluate(System(**cfg['system']),cfg['seed'],cfg['calls'],cfg.get('challenge','dense'),a.workers,
                  progress=lambda data:save(out/(cfgfile.stem+'.partial.json'),data),checkpoint=hold)
        except Exception:
            row=dict(status='rejected',error=traceback.format_exc(),config=cfg)
        row['submitted_file']=cfgfile.name
        row['start_utc']=datetime.fromtimestamp(tick,timezone.utc).isoformat()
        row['finish_utc']=datetime.now(timezone.utc).isoformat()
        save(out/cfgfile.name,row)
        if row.get('status')=='ok' and hold.exists(): hold.unlink()
        info={k:v for k,v in row.items() if k in ['status','error','mean_total_fj','worst_local_gain_db','one_stage_rms','two_stage_rms','start_utc','finish_utc','submitted_file']}
        with log.open('a') as f:print(json.dumps(info),file=f)
        print(info,flush=True)
if __name__=='__main__': main()
