"""Loaded 128-real MVM using an image converter and two DFG matrix arms."""
import datetime,json
import numpy as np
from tile_packet import HERE
from iq_pair import replay,geometry
from taper_holdout import BASE


def main():
    path=HERE/'double-dfg-iq-pilot.jsonl';done=set()
    if path.exists():done={x['case'] for x in map(json.loads,path.open())}
    with path.open('a',buffering=1) as out:
        for kap in [.30,.55,.80,1.05]:
            for eta in [.032,.12,.4]:
                for real in [False,True]:
                    c={**BASE,'linear_branch':'double-DFG','image_conversion':kap,'image_slope':eta,'image_lifetime':512,'image_vacuum':True,'image_selector_db':.8,
                       'image_return_db':1.08,'image_guide_db':.25,'image_pump_guide_db':.5,'cg_steps':8,'cg_extra_bins':4,'brightness':90000.,'gain':27.5,'joint_epochs':1,'nsp':1.6,
                       'image_pump_walk_ps':3. if real else 0.,'image_idler_walk_ps':.25 if real else 0.,'image_gdd_fs2':800. if real else 0.,'image_cells':3 if real else 1,
                       'image_rk_steps':3,'image_filter_leak_db':-35. if real else -99.,'samples':512 if real else 280,'deployment_trim_db':.25}
                    nm=f'kappa{kap} eta{eta} finite{real}'
                    if nm in done:continue
                    try:
                        with np.errstate(over='raise',invalid='raise'):r=replay(c,39156719,12)
                        json.dumps(r,allow_nan=False)
                    except (ArithmeticError,ValueError) as e:r=dict(failed=str(e),settings=c)
                    out.write(json.dumps(dict(case=nm,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),layout=geometry(c),result=r),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
