"""Physical two-lane native slot boundary at 40 ps + 12 ps switch guard, near 100 mm²."""
import datetime,json
import numpy as np
from tile_packet import HERE
from independent_holdouts import specs
from temporal_twin import TemporalTwin,geometry
from iq_pair import replay
from same_mode_study import points
from copy import deepcopy


def cases():
    _,base,_,_,_=next(x for x in specs() if x[0]=='time128-packed')
    for name,lap,B,gain,trim,est in [('guard52',208.,160000.,26.,.52,.025),('guard52.5',210.,160000.,26.,.40,.035),('wide-headroom',208.,180000.,26.,1.15,.03)]:
        c={**base,'clock_ps':lap,'brightness':B,'gain':gain,'deployment_trim_db':trim,'head_assumed_depletion':est,'record_source_ledger':True}
        g=geometry(c);c.update(issue_ps=g['issue_ps'],issue_pattern_ps=g['issue_pattern_ps']);yield name,c,g

def main():
    p=HERE/'packed-100-holdouts.jsonl';lock=HERE/'packed-100-lock.json';pts=list(cases());seeds=[(61032977,377951),(98731293,380557),(72819113,393871)]
    if not lock.exists():lock.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),pre_registered=True,
        seeds=seeds,candidates=[dict(case=l,settings=c,layout=g) for l,c,g in pts]),indent=1))
    done=set()
    if p.exists():done={(x['case'],x['seed']) for x in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for seed,dev in seeds:
            for lab,c,g in pts:
                if (lab,seed) in done:continue
                c={**c,'device_seed':dev}
                try:
                    with np.errstate(over='raise',invalid='raise'):r=replay(c,seed,96,factory=TemporalTwin)
                    json.dumps(r,allow_nan=False)
                except (ArithmeticError,ValueError) as e:r=dict(failed=str(e),settings=c)
                out.write(json.dumps(dict(case=lab,seed=seed,device_layer_seeds=[dev,dev+1],utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
