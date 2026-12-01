"""Compare fresh and repeated W on a long-lived, within-vector shared pump train."""
import json,datetime
import numpy as np
from tile_packet import HERE,replay
from taper_holdout import BASE
from resident_tours import ResidentTaper,ResidentMaterial
from local_area import local


def run():
    p=HERE/'resident-tours-pilot-v2.jsonl';done=set()
    if p.exists():done={v['case'] for v in map(json.loads,p.open())}
    with p.open('a',buffering=1) as f:
        for R in [1,96]:
            for J in [2,3,4,6,8]:
                for g,br in [(28.5,180000.),(26.,100000.),(23.,56000.)]:
                    for coupler in ([.50,.75] if R==1 else [.75,.92]):
                        nm=f'R{R} J{J} G{g} B{br} k{coupler}'
                        if nm in done:continue
                        c={**BASE,'family':'taper','gate_mm':1.9,'pack':1,'tours':J,'gain':g,'brightness':br,'loaded_epochs':1,'deployment_trim_db':.15,
                          'nsp':1.6,'return_calibration':'nominal','cg_steps':8,'coupler':coupler,'reads':R}
                        geo=local(c);P=8;issue=(J+1)*P*200.;geo.update(issue_ps=issue,Gvector_s=1000/issue,useful_TOPS=2*64**2/issue,TOPS_mm2=2*64**2/(issue*geo['estimated_area_mm2']),
                          useful_tours=J,clear_tours=1,mask_ring_ps=P*200.,mask_slots_per_site=P,unique_programmed_mask_slots=P*8,external_fiber_m=.00020*P*200.)
                        c['issue_ps']=issue
                        try:
                            with np.errstate(over='raise',invalid='raise'):r=replay(c,67183019,12,1,factory=ResidentTaper)
                            json.dumps(r,allow_nan=False)
                        except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
                        f.write(json.dumps(dict(case=nm,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=geo,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':run()
