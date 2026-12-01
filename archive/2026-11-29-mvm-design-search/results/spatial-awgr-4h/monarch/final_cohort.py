"""Lock revised photon, pump-refill and material choices before independent final replays."""
import argparse,datetime,hashlib,json
import numpy as np
from tile_packet import HERE
from iq_pair import replay
from head_restore import cases as restored
from same_mode_study import points as stagg
from same_fold import cases as folded
from matched_head import configs as echo
from resident_iq import configs as reused,ResidentIQ
from temporal_twin import TemporalTwin
from twin_slip import TwinSlip

SEEDS=[(86342731,330037),(67158219,346831),(99712439,361183)]
def rows():
    for label,match in [('restored-fold128-offline',lambda c:c['joint_epochs']==0 and c['head_assumed_depletion']==.06),
                         ('restored-fold128-loaded',lambda c:c['joint_epochs']==1 and c['deployment_trim_db']==.55 and c['head_assumed_depletion']==.06)]:
        _,c,g,cl=next(x for x in restored() if x[3]==TwinSlip and match(x[1]))
        yield label,c,g,cl
    _,c,g=next(x for x in reused() if x[1]['reads']==1 and x[1]['brightness']==145000 and x[1]['inner_tours']==2 and x[1]['joint_epochs']==0)
    yield 'fresh128-two-tours',dict(c,head_assumed_depletion=.035,record_source_ledger=True),g,ResidentIQ
    _,c,g=next(x for x in folded() if x[1].get('coupon') is None and x[1]['joint_epochs']==1 and x[1]['head_equivalent_degenerate_SHG_Wcm2']==46.15)
    yield 'same-mode-fold128',c,g,TwinSlip
    for lab,clause in [('same-mode-stagger128-offline',lambda c:c['pitch']==16 and c['joint_epochs']==0 and c.get('coupon') is None),
                       ('same-mode-stagger128-material',lambda c:c['pitch']==16 and c['joint_epochs']==1 and c.get('coupon') is not None)]:
        _,c,g=next(x for x in stagg() if clause(x[1]));yield lab,c,g,TemporalTwin
    _,c,g=next(x for x in echo() if x[1]['head_echo_segments']==2 and x[1]['image_length_mm']==4.5 and x[1]['joint_epochs']==1)
    yield 'echo128-material',c,g,TemporalTwin

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--group',choices=['practical','physical']);ap.add_argument('--lock-only',action='store_true');args=ap.parse_args()
    pts=[v for v in rows() if (v[0].startswith(('same','echo')))==(args.group=='physical')];key=args.group;lock=HERE/f'final-{key}-lock.json';p=HERE/f'final-{key}-holdouts.jsonl'
    if not lock.exists():
        lock.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seeds=SEEDS,locked_before_evaluation=True,
          basis='New matrix-pair, noise and chip-pair holdouts. Labels with loaded use modeled per-W calibration. See separate actually measured calibration frame and source bandwidth.',
          candidates=[dict(case=l,settings=c,layout=g,factory=cl.__name__) for l,c,g,cl in pts]),indent=1))
    else:
        known={v['case']:v for v in json.loads(lock.read_text())['candidates']};pts=[(l,known[l]['settings'],known[l]['layout'],cl) for l,c,g,cl in pts]
    if args.lock_only:return
    done=set()
    if p.exists():done={(x['case'],x['seed']) for x in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for seed,dev in SEEDS:
            for lab,cc,g,cl in pts:
                if (lab,seed) in done:continue
                c={**cc,'device_seed':dev,'record_source_ledger':True};calls=96
                try:
                    with np.errstate(over='raise',invalid='raise'):r=replay(c,seed,calls,factory=cl)
                    json.dumps(r,allow_nan=False)
                except (ArithmeticError,ValueError) as e:r=dict(failed=str(e),settings=c)
                out.write(json.dumps(dict(case=lab,seed=seed,device_layer_seeds=[dev,dev+1],utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
