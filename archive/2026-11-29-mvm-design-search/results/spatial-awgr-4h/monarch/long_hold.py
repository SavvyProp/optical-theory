"""512 truly independent vectors on the same 128×128 optical weights and fixed mono head."""
import datetime,json
import numpy as np
from tile_packet import HERE
from iq_pair import replay
from independent_holdouts import specs
from final_cohort import rows

def main():
    p=HERE/'512-read-iq.jsonl';done=set()
    if p.exists():done={x['case'] for x in map(json.loads,p.open())}
    _,c,cl,g,_=next(x for x in specs() if x[0]=='time128-resident');pts=[('time128',c,cl,g)]
    _,f,gg,cc=next(x for x in rows() if x[0]=='restored-fold128-loaded');pts.append(('fold128',f,cc,gg))
    with p.open('a',buffering=1) as out:
        for jitter,ph,mem in [(0.,0.,1.),(.4,.008,1.),(.4,.008,.94)]:
            for lab,base,cls,g0 in pts:
                name=f'{lab} fs/read{jitter} rad/read{ph} memory{mem}'
                if name in done:continue
                c={**base,'reads':512,'image_lifetime':512,'fiber_timing_step_fs':jitter,'fiber_phase_step_rad':ph,'fiber_drift_memory':mem,'image_phase_step_rad':ph,'image_phase_memory':mem,
                    'device_seed':471719,'record_source_ledger':True,'record_window':64}
                try:
                    with np.errstate(over='raise',invalid='raise'):r=replay(c,67717281,512,factory=cls)
                    json.dumps(r,allow_nan=False)
                except (ArithmeticError,ValueError) as e:r=dict(failed=str(e),settings=c)
                out.write(json.dumps(dict(case=name,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g0,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
