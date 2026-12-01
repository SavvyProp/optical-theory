"""Independent held-out same-mode head after pricing the measured pilot's mono depletion."""
import datetime,json
import numpy as np
from tile_packet import HERE
from iq_pair import replay
from same_fold import cases
from twin_slip import TwinSlip

def main():
    f=HERE/'same-mode-compensated-holdouts.jsonl';lock=HERE/'same-mode-compensated-lock.json';pts=[]
    for label,ep,mod,trim,d in [('coupon-free-direct',0,False,.40,.14),('coupon-free-sim-loaded',1,False,.55,.14),('material-loaded',1,True,.55,.14)]:
        _,c,g=next(x for x in cases() if x[1]['joint_epochs']==ep and ('coupon' in x[1])==mod and x[1]['head_equivalent_degenerate_SHG_Wcm2']==46.15)
        pts.append((label,{**c,'head_assumed_depletion':d,'deployment_trim_db':trim},g))
    seeds=[(74718413,402137),(65927317,419597),(87983127,423751)]
    if not lock.exists():lock.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),seeds=seeds,pre_registered=True,
       fixed_head_refill='Nominal assumed 14% optical high-mode depletion; short training case 86013731 showed ≈12.8% intracore depletion plus finite projection. Same assumption for every new W and tested chip.',
       candidates=[dict(case=l,settings=c,layout=g) for l,c,g in pts]),indent=1))
    done=set()
    if f.exists():done={(z['case'],z['seed']) for z in map(json.loads,f.open())}
    with f.open('a',buffering=1) as out:
        for seed,dev in seeds:
            for label,c,g in pts:
                if (label,seed) in done:continue
                try:
                    with np.errstate(over='raise',invalid='raise'):r=replay({**c,'device_seed':dev},seed,96,factory=TwinSlip)
                    json.dumps(r,allow_nan=False)
                except (ArithmeticError,ValueError) as e:r=dict(failed=str(e),settings=c)
                out.write(json.dumps(dict(case=label,seed=seed,device_layer_seeds=[dev,dev+1],utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
