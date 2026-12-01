import json,datetime
import numpy as np
from tile_packet import HERE
from iq_pair import replay
from temporal_twin import TemporalTwin,geometry
from twin_study import configs


def panel():
    base=next(configs())[1]
    for s in [15,13]:
        for kap,eta in [(.35,.032),(.50,.12),(.70,.12),(.70,.40),(.90,.40)]:
            for br,g,nf in [(90000.,27.,1.6),(145000.,26.,2.3)]:
                c={**base,'temporal_iq':True,'stride':s,'image_gap_bins':0,'cg_extra_bins':4,'samples':320,'steps':6,'image_conversion':kap,'image_slope':eta,'image_length_mm':6.,
                   'image_cells':2,'image_rk_steps':3,'image_pump_walk_ps':2.,'image_idler_walk_ps':.20,'image_gdd_fs2':500.,'image_selector_db':.4,'time_mux_db':.4,
                   'head_mode_isolation_db':35.,'brightness':br,'gain':g,'nsp':nf,'joint_epochs':1,'cg_steps':10,'clock_ps':200.,'idler_lap_db':.10,'issue_ps':1800.}
                yield f's{s} kappa{kap} eta{eta} B{br} G{g}',c

def main():
    p=HERE/'temporal-iq-pilot.jsonl';done=set()
    if p.exists():done={x['case'] for x in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for name,c in panel():
            if name in done:continue
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,63149017,12,factory=TemporalTwin)
            except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
            out.write(json.dumps(dict(case=name,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=geometry(c),result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
