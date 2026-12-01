"""Actual finite three-wave interaction for paired I/Q input in both programmable bands/modes."""
import datetime,json,math
import numpy as np
from tile_packet import HERE
from iq_pair import replay
from twin_study import configs
from temporal_study import panel
from twin_band import TwinBand,geometry as band_layout
from temporal_twin import TemporalTwin,geometry as time_layout
from local_area import V_MM_PER_PS


def cases():
    early=json.loads((HERE/'intermodal-staggered-early.json').read_text());cup=early[0]['loaded']['settings']['coupon']
    for kind,base,cls,geo in [('time',next(panel())[1],TemporalTwin,time_layout),('band',next(configs())[1],TwinBand,band_layout)]:
        for L,mux in [(3.,.1),(4.5,.1),(5.5,.1),(3.5,.8)]:
            if kind=='band' and L==3.:continue
            for br,g in [(90000.,27.),(140000.,26.)]:
                c={**base,'image_slope':.12,'image_conversion':.63,'image_lifetime':512,'image_cells':2,'image_pump_walk_ps':2.,'image_idler_walk_ps':.20,'image_gdd_fs2':500.,'brightness':br,'gain':g,
                   'samples':320 if kind=='time' else 512,'cg_steps':6,'joint_epochs':1,'slices':2,'steps':4,'pump_db':1.8,'coupon':{**cup,'length_mm':L,'segments':1,'native_mux_db':mux},
                   'isolation_db':42.,'facet_offset':.12,'material_tap':1.,'strict_source':True,'return_calibration':'nominal','image_filter_leak_db':-99.}
                lap=max(200.,20*math.ceil((L+8)*2/(20*V_MM_PER_PS)));c['clock_ps']=lap;g0=geo(c);c['issue_ps']=g0['issue_ps']
                yield f'{kind} L{L} mux{mux} B{br}',c,cls,g0

def main():
    p=HERE/'twin-material-pilot-v2.jsonl';done=set()
    if p.exists():done={x['case'] for x in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for name,c,cls,g in cases():
            if name in done:continue
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,7218817,6,factory=cls)
                json.dumps(r,allow_nan=False)
            except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
            out.write(json.dumps(dict(case=name,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
