"""Periodic optical scattering in the proposed 5 GHz high-band exchange switch.

This circuit-only check uses actual compiled 770 nm waveforms and a specified
guide residual fraction. It computes the additional secondary-slot injections
needed for calibrated finite extinction; it does not model native slot mixing.
"""
import argparse
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import replay


def audit(array,cfg,exchange):
    masks=array.pumps
    sites=array.sites
    width=array.FS
    gu=exchange["guide_residual_power"]
    a_local=10**(-exchange["local_bus_db"]/20)*math.sqrt(gu)
    sw=10**(-exchange["switch_insert_db"]/20)
    fiber=10**(-cfg.get("return_db",3.3)/20)
    zero=np.zeros_like(masks[0])
    center_ps=(array.u-.5)*1000/24
    angle=2*np.pi*.005*center_ps
    measurements=[]
    for shape,db in (("flat",300.),("flat",20.),("third",20.),("sine",20.),
                     ("third",15.),("third",25.)):
        if shape=="flat":
            wave=np.ones_like(angle)
        elif shape=="sine":
            wave=np.cos(angle)
        else:
            wave=(9*np.cos(angle)-np.cos(3*angle))/8
        # The ER is specified as a power contrast at the center of a packet.
        theta=np.arctan(10**(-db/20))+np.pi/4*(1-wave)
        ra=np.sin(theta);ta=np.cos(theta)
        rb=ta;tb=-ra
        # The optical clock has a dark 67th native lap.
        horizon=len(masks)+1
        n,coupled,back,bcancel,bdist,bdest=[np.zeros(sites) for _ in range(6)]
        overlap=np.zeros(sites,dtype=complex)
        for t in range(horizon):
            prev=masks[t-1] if t>0 else zero
            curr=masks[t] if t<len(masks) else zero
            nxt=masks[t+1] if t+1<len(masks) else (masks[0] if t==horizon-1 else zero)
            # At A, local light is the preceding B residual. At B the external
            # input is intentionally dark. The physical A→B cut is traversed
            # twice before the packet is launched into the external memory.
            loc_a=a_local**2*sw*rb*prev
            ext_a=(curr/sw-ra*loc_a)/ta
            next_loc_a=a_local**2*sw*rb*curr
            next_ext_a=(nxt/sw-ra*next_loc_a)/ta
            # D=132 external ticks. The following A switch returns to this A
            # phase next superframe. The following B leakage requires a real
            # coherent cancellation at the B input of the same next frame.
            next_out_a=sw*(-ta*next_loc_a+ra*next_ext_a)
            next_out_b=sw*(-tb*a_local*nxt)
            norm=lambda z: np.sum(abs(z)**2,axis=-1)/width
            n+=norm(curr)
            coupled+=norm(ext_a)
            back+=norm(next_out_a)+norm(next_out_b)
            bcancel+=norm(next_out_b)
            overlap+=np.sum(ext_a.conj()*next_out_a,axis=-1)/width
            bdist+=norm((rb-1)*sw*a_local*curr)
            bdest+=norm(sw*a_local*curr)
        # A physical phase trim per returning pump bank is already present.
        f=1/(cfg["reads"]/2)
        stiff=coupled.sum()
        b=(1-f)*fiber**2*back.sum()
        k=(1-f)*fiber*np.abs(overlap).sum()
        opt=2*k/(stiff+b+np.sqrt(max(0.,(stiff+b)**2-4*k*k)))
        def cost(u):
            return (stiff-2*u*k+u**2*b)/((1-u**2)*n.sum())
        cal=cost(opt)
        measurements.append(dict(waveform=shape,center_extinction_db=db,
                     source_pj_per_direct_first_guide_pj_per_pair=cal,
                     source_pj_per_direct_pj_fixed_feedback=cost(exchange["fixed_feedback"]),
                     optimum_weight_feedback=float(opt),
                     B_time_window_rms_pump_distortion=float(np.sqrt(bdist.sum()/bdest.sum())),
                     secondary_slot_fraction_of_hot_source=float((opt*fiber)**2*bcancel.sum()/
                                      (coupled.sum()-2*opt*fiber*abs(overlap).sum()+opt**2*fiber**2*back.sum()))))
    ref=measurements[0]["source_pj_per_direct_first_guide_pj_per_pair"]
    for m in measurements:
        m["percent_more_matrix_source_vs_perfect_switch"]=100*(m["source_pj_per_direct_first_guide_pj_per_pair"]/ref-1)
    return measurements


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--switch-insert-db",type=float,default=.4)
    ap.add_argument("--local-bus-db",type=float,default=.66)
    ap.add_argument("--guide-residual-power",type=float,default=.983)
    ap.add_argument("--fixed-feedback",type=float,default=.49)
    args=ap.parse_args()
    cfg=json.loads(args.config.read_text())
    data=[]
    params=dict(guide_residual_power=args.guide_residual_power,switch_insert_db=args.switch_insert_db,
                local_bus_db=args.local_bus_db,fixed_feedback=args.fixed_feedback)
    Original=replay.Array
    class Stop(Exception):
        pass
    class Capture(Original):
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            data.extend(audit(self,cfg,params))
            raise Stop()
    with patch.object(replay,"Array",Capture):
        try:
            replay.run(cfg)
        except Stop:
            pass
    args.out.write_text(json.dumps(dict(settings=cfg,exchange=params,results=data),indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
