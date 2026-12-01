"""Finite material and head walk for the no-router wide-real Fourier-Hankel fold."""
import datetime,json
import numpy as np
from tile_packet import HERE
from twin_slip_panel import configs
from twin_slip import TwinSlip,geometry
from iq_pair import replay


def points():
    base=next(configs())[1]
    cup=json.loads((HERE/'material-slip-early.json').read_text())[0]['config']['coupon']
    for L,tap,mux,lap in [(3.,.55,.1,.05),(2.,.65,.1,.05),(3.,.55,.8,.05),(3.,.55,.1,.15),(4.,.50,.1,.05)]:
        for exact in [0,1]:
            c={**base,'coupon':{**cup,'length_mm':L,'segments':1,'native_mux_db':mux},'material_tap':tap,'lap_db':lap,'pump_db':1.8,'bypass_db':.025,
              'slices':2,'steps':4,'cg_steps':4,'joint_epochs':exact,'brightness':75000.,'gain':27.,'deployment_trim_db':.55,
              'image_slope':.12,'image_idler_walk_ps':1.8,'image_pump_walk_ps':2.8,'image_cells':3,'image_gdd_fs2':500.,'isolation_db':45.}
            geo=geometry(c);c['issue_ps']=geo['issue_ps']
            yield f'L{L} tap{tap} mux{mux} lap{lap} e{exact}',c,geo

def main():
    p=HERE/'folded-iq-material-v2.jsonl';done=set()
    if p.exists():done={r['case'] for r in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for tag,c,g in points():
            if tag in done:continue
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,97198161,8,factory=TwinSlip)
                json.dumps(r,allow_nan=False)
            except (ArithmeticError,ValueError) as e:r=dict(failed=str(e),settings=c)
            out.write(json.dumps(dict(case=tag,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
