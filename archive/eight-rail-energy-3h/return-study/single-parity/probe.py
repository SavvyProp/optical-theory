"""One real tile's source norm and calibration fit, without propagation or an energy claim."""
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
driver=runpy.run_path(str(HERE/"physical.py"))
sys.path.insert(0,str(HERE))
import calibration


class Finished(Exception):
    pass


def run():
    cfg=json.loads((HERE/"routed-normal.config.json").read_text())
    original=calibration.compile_half
    def one(op,w):
        trace=original(op,w,stop_after_first_tile=True)
        raise Finished(trace)
    results=[]
    cases=[(0,0,3,None),(0,0,8,None),(0,.015,3,None),(0,.03,6,.02),
           (0,.015,6,.005),(0,.015,12,.001),(0,.015,12,0.),
           (-10,0,3,None),(-10,.015,3,None),(10,0,3,None),(10,.015,3,None),
           (50,0,3,None),(50,.015,3,None),(50,.04,6,.02)]
    for gvd,ridge,steps,reg in cases:
        config=dict(cfg,passive_signal_beta2_ps2_km=gvd,passive_partial_beta2_ps2_km=gvd)
        with patch.object(calibration,"compile_half",one):
            try:
                driver["run"](config,0.,493721,2,3,"dense","projected",steps,reg,True,ridge)
            except Finished as done:
                results.append(dict(done.args[0],passive_gvd_ps2_per_km=gvd))
            else:
                raise RuntimeError("The single-tile probe did not stop after calibration.")
    (HERE/"probe.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
    return results


if __name__=="__main__":
    for row in run():
        print(row)
