"""Use complete calibrated tile masks to screen DFG length before two-stage validation."""
import json
from pathlib import Path
from unittest.mock import patch

from probe import Finished, calibration, driver

HERE=Path(__file__).resolve().parent


def run():
    reference=json.loads((HERE/"routed-normal.config.json").read_text())
    raw=[]
    original=calibration.compile_half
    def collect(op,w):
        raise Finished(original(op,w,stop_after_first_tile=True))
    for card in ("narrow_ridge_model","reference_low_loss"):
        for mm in (.65,.75,.85,.95,1.,1.05,1.10,1.15,1.20,1.30):
            data=dict(material_card=card,guide_mm=mm)
            cfg=dict(reference,material_card=card,length_mm=mm)
            with patch.object(calibration,"compile_half",collect):
                try:
                    driver["run"](cfg,-1.25,493721,2,3,"dense","projected",3,.035,True,.015)
                except Finished as done:
                    data.update(done.args[0])
                except ValueError as exc:
                    data["rejected"]=str(exc)
            raw.append(data)
    (HERE/"length-probe.json").write_text(json.dumps(raw,indent=2,allow_nan=False)+"\n")
    return raw


if __name__=="__main__":
    for v in run():
        print(v["material_card"],v["guide_mm"],v.get("pretrim_single_tile_launch_pj",v.get("rejected")))
