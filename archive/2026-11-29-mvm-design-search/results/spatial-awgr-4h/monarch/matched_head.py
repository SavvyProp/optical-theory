"""Use one scalar modal coupon for both the programmable core and fixed head, with or without modal echo."""
import datetime,json,math
import numpy as np
from tile_packet import HERE
from iq_pair import replay
from temporal_twin import TemporalTwin,geometry
from temporal_study import panel
from material_tile import ModalCoupon,strength,walks


def configs():
    c0=next(panel())[1];cup=json.loads((HERE/'intermodal-staggered-early.json').read_text())[0]['loaded']['settings']['coupon']
    for J,L in [(1,3.),(2,4.5),(4,6.),(2,3.),(4,4.5),(8,6.)]:
        for md,sd,corefit in [(0.1,.15,0),(.1,.40,1),(.8,.40,0)]:
            pulse=ModalCoupon(**{**cup,'length_mm':L,'segments':1,'native_mux_db':0.});wp,wi=walks(pulse)
            c={**c0,'image_conversion':.60,'image_slope':strength(pulse,25.),'image_length_mm':L,'image_idler_walk_ps':wi,'image_pump_walk_ps':wp,'image_cells':2,'image_rk_steps':2,
                'image_gdd_fs2':500.,'image_guide_db':L/10*pulse.native_db_cm,'image_pump_guide_db':L/10*pulse.high_db_cm,'head_echo_segments':J,'head_echo_low_db':sd,'head_echo_high_db':.18,'head_echo_mix_db':-40.,
                'head_echo_phase_rad':.015,'coupon':{**cup,'length_mm':4.5,'segments':1,'native_mux_db':md},'material_tap':1.,'slices':2,'steps':4,'pump_db':1.8,'isolation_db':42.,'facet_offset':.12,
                'strict_source':True,'record_source_ledger':True,'samples':320,'joint_epochs':corefit,'cg_steps':7,'brightness':130000.,'gain':26.5,'nsp':1.6,'deployment_trim_db':.35}
            g=geometry(c);c['issue_ps']=g['issue_ps'];yield f'J{J} L{L} core-mux{md} swap{sd} fit{corefit}',c,g

def main():
    p=HERE/'matched-head-pilot.jsonl';done=set()
    if p.exists():done={x['case'] for x in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for label,c,g in configs():
            if label in done:continue
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,69318711,8,factory=TemporalTwin)
                json.dumps(r,allow_nan=False)
            except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
            out.write(json.dumps(dict(case=label,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=g,result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
