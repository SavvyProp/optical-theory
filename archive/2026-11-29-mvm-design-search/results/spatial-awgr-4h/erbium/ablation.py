"""Isolate the contributions to finite time response of the candidate gain module."""
from dataclasses import replace,asdict
import json
import numpy as np
from edf import HERE,Er,setup,run

def main():
    out=HERE/'matched-ablation.jsonl'
    q=Er(pump_optical_mw=18.)
    q0=replace(q,fiber_m=0.,span_gain_droop_db=0.,ripple_db=0.,pdg_db=0.,
               residual_delay_fs=0.,residual_rotation_rad=0.)
    choices={'flat':q0,'dispersion-only':replace(q0,fiber_m=20.),'spectral-only':replace(q,fiber_m=0.),
             'uncompensated':q,'matched-compensated':replace(q,compensation_gdd_ps2=.44,compensation_loss_db=.4)}
    with out.open('w',buffering=1) as fp:
        for b in [90000,180000,45000]:
            for key,setting in choices.items():
                try:
                    c,layout=setup(2,4,64,2,25.,'locked',opts=dict(bright=b,fit_steps=4,physical_final_return=True))
                    r=run(c,layout,setting,747213,16)
                    row=dict(case=key,bright=b,setting=asdict(setting),result=r)
                except (ValueError,ArithmeticError) as exc:row=dict(case=key,bright=b,failed=str(exc))
                fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
