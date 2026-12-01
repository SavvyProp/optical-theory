"""Pilot for a 128-real operator on 64 complex comb teeth with shared DFG sites."""
import datetime,json
import numpy as np
from tile_packet import HERE
from iq_pair import replay
from twin_band import TwinBand,geometry
from taper_holdout import BASE


def configs():
    for s,gap,extra in [(9,14,3),(11,8,0),(9,20,5)]:
        for kap,eta in [(.40,.032),(.55,.12),(.75,.12),(.85,.40)]:
            for finite in [False,True]:
                c={**BASE,'m':8,'k':8,'stride':s,'pitch':25.,'linear_branch':'twin-band','image_gap_bins':gap,'image_conversion':kap,'image_slope':eta,'image_lifetime':512,
                    'image_vacuum':True,'image_selector_db':.40,'image_return_db':1.08,'image_guide_db':.25,'image_pump_guide_db':.5,
                    'image_cells':3 if finite else 1,'image_pump_walk_ps':3. if finite else 0.,'image_idler_walk_ps':.25 if finite else 0.,'image_gdd_fs2':800. if finite else 0.,
                    'image_rk_steps':3,'image_filter_leak_db':-99.,'samples':640,'steps':6,'cg_steps':9,'cg_extra_bins':extra,'pump_cap':516,'joint_epochs':1,
                    'brightness':90000.,'gain':27.5,'trim':.45,'deployment_trim_db':.2,'nsp':1.6,'return_calibration':'nominal','gate_mm':1.9,'pack':2}
                yield f's{s} gap{gap} kappa{kap} eta{eta} finite{finite}',c

def main():
    p=HERE/'twin-band-pilot.jsonl';done=set()
    if p.exists():done={x['case'] for x in map(json.loads,p.open())}
    with p.open('a',buffering=1) as out:
        for name,c in configs():
            if name in done:continue
            try:
                with np.errstate(over='raise',invalid='raise'):r=replay(c,3197671,12,factory=TwinBand)
                json.dumps(r,allow_nan=False)
            except (ValueError,ArithmeticError) as e:r=dict(failed=str(e),settings=c)
            out.write(json.dumps(dict(case=name,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=geometry(c),result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
