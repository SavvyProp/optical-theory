"""Coherent repeated full tours at fixed guides; no new phase banks or spatial parts."""
import datetime,json,math
import numpy as np
from tile_packet import HERE,replay
from taper_holdout import BASE
from loaded_fit import LoadedTaper
from source_frontend import SourceTaper
from material_taper import MaterialTaper
from local_area import local


def cases():
    for J in [1,2,3,4,6,8]:
        for g,br in [(28.5,180000.),(26.,100000.),(24.5,75000.),(23.,56000.)]:
            c={**BASE,'family':'taper','gate_mm':1.9,'pack':2,'tours':J,'gain':g,'brightness':br,'loaded_epochs':1,'deployment_trim_db':.2,
               'nsp':1.6,'strict_source':True,'return_calibration':'nominal','cg_steps':8}
            yield f'J{J} G{g} B{br} nominal',c,SourceTaper
    row=json.loads((HERE/'intermodal-staggered-early.json').read_text())[0]['loaded']['settings']['coupon']
    for J in [1,2,3,4]:
        for L,tap,mux in [(3.,.65,.1),(3.,1.,.1),(4.5,1.,.8)]:
            c={**BASE,'family':'material-taper','gate_mm':1.9,'pack':2,'tours':J,'gain':26.,'brightness':100000.,'loaded_epochs':1,'deployment_trim_db':.2,'nsp':1.6,
                'stride':13,'cg_steps':6,'cg_extra_bins':3,'return_calibration':'nominal','coupon':{**row,'length_mm':L,'segments':1,'native_mux_db':mux},
                'material_tap':tap,'slices':2,'steps':4,'pump_db':1.8,'isolation_db':42.}
            yield f'modal J{J} L{L} tap{tap} mux{mux}',c,MaterialTaper


def main():
    path=HERE/'coherent-tours-pilot.jsonl';done=set()
    if path.exists():done={v['case'] for v in map(json.loads,path.open())}
    with path.open('a',buffering=1) as out:
        for name,c,cls in cases():
            if name in done:continue
            layout=local(c);c['issue_ps']=layout['issue_ps'];
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,119327,10,1,factory=cls)
                json.dumps(r,allow_nan=False)
            except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
            out.write(json.dumps(dict(case=name,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=layout,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
