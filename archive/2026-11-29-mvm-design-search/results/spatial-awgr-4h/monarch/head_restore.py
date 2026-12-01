"""Restore expected mono image pump depletion with one constant source setting per workload.

The fixed head sees the input distribution regardless of W. A device-level
mean depletion estimate changes the coherent top-up for all subsequent W;
every additional injected photon is charged. Low-activity and aligned inputs
are examined as holdouts against this compensation law.
"""
import datetime,json
import numpy as np
from tile_packet import HERE
from iq_pair import replay
from twin_slip_panel import configs as folded
from twin_slip import TwinSlip,geometry as fg
from temporal_study import panel
from temporal_twin import TemporalTwin,geometry as tg
from resident_iq import ResidentIQ,geometry as rg

def cases():
    fc=next(folded())[1];t0=next(panel())[1]
    for cl,fg0,base,ds in [(TwinSlip,fg,fc,[.06,.10,0.]),(TemporalTwin,tg,t0,[.04,.07,0.]),(ResidentIQ,rg,{**t0,'inner_tours':2,'reads':1,'coupler':.55},[.03,.06,0.])]:
        for dep in ds:
            for ep,trim in [(0,.50),(1,.55),(1,.85)]:
                c={**base,'joint_epochs':ep,'deployment_trim_db':trim,'head_assumed_depletion':dep,'record_source_ledger':True,'strict_source':True,'steps':5,'cg_steps':6,'image_conversion':.55,'image_slope':.12,
                   'brightness':75000. if cl==TwinSlip else 110000.,'gain':27.,'nsp':1.6}
                g=fg0(c);c['issue_ps']=g['issue_ps'];yield f'{cl.__name__} d{dep} e{ep} trim{trim}',c,g,cl

def main():
    p=HERE/'head-restoration-pilot.jsonl';done=set()
    if p.exists():done={x['case'] for x in map(json.loads,p.open())}
    with p.open('a',buffering=1) as f:
        for tag,c,g,cl in cases():
            if tag in done:continue
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,63731893,24,factory=cl)
                json.dumps(r,allow_nan=False)
            except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
            f.write(json.dumps(dict(case=tag,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
