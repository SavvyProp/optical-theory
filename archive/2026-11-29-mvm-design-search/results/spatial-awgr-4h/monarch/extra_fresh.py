import datetime,json
import numpy as np
from fresh_stream import stream
from resident_iq import configs,ResidentIQ
from tile_packet import HERE


def main():
    p=HERE/'within-vector-fresh-stream.jsonl';done=set()
    if p.exists():done={(z['case'],z['seed']) for z in map(json.loads,p.open())}
    pts=[(tag,c,g) for tag,c,g in configs() if c['reads']==1 and c['joint_epochs']==0 and c['brightness']==90000. and c['inner_tours'] in (2,3)]
    with p.open('a',buffering=1) as out:
        for seed,dev in [(72153551,271903),(57183647,292001)]:
            for tag,c,g in pts:
                lab='time128 actual '+tag
                if (lab,seed) in done:continue
                c={**c,'head_assumed_depletion':.03,'record_source_ledger':True}
                try:
                    with np.errstate(over='raise',invalid='raise'):r=stream(lab,(lab,c,ResidentIQ,g,True),seed,dev,8)
                    json.dumps(r,allow_nan=False)
                except (ValueError,ArithmeticError) as e:r=dict(case=lab,seed=seed,failed=str(e))
                r['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();out.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
