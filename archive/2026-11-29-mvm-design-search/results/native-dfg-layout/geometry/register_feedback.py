"""One reciprocal 2x2 optical time switch used for both storing and releasing a prefix.

A DFG branch delivers a 40 ps optical field. The same switch is traversed once
by the suffix and twice by the prefix, separated by exactly one 40 ps lap.
"""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'results/native-dfg-15min/compiler'))
import handoff

TP=40.
MM_PS=.299792458/2.2


def layout(gate=1.9):
    # A straight output and one full optical racetrack, including the gate itself.
    radius=(TP*MM_PS-2*gate)/(2*np.pi)
    w=gate+2*radius+.10
    h=2*radius+.125+.10
    return dict(group_index=2.2,gate_length_mm=gate,gate_site_width_mm=.25,minimum_turn_radius_mm=radius,
                feedback_delay_ps=TP,feedback_total_mm=TP*MM_PS,
                extra_passive_path_per_released_prefix_mm=TP*MM_PS-gate,
                width_mm=w,height_mm=h,area_mm2=w*h,
                outside_port_lead_mm_each=radius+.05,
                max_gate_length_mm_with_point25mm_bends=(TP*MM_PS-2*np.pi*.25)/2,
                common_postgate_delay_ps=30.,alignment_delay_ps=[30+gate/MM_PS,20.,10.,0.],
                bypass_lengths_mm=[30*MM_PS+gate,20*MM_PS,10*MM_PS,0.])


def scatter(t,shift,edge,er):
    leakage=math.atan(10**(-er/20))
    swing=math.pi/2-2*leakage
    # Start crossed. Select bar at shift, then cross at the native frame end.
    state=1-ndtr((t-shift)*2.5631/edge)+ndtr((t-TP)*2.5631/edge)
    phase=leakage+swing*state
    return np.cos(phase),np.sin(phase)


def make_window(edge_ps,gate_loss_db,er=40.,gate_mm=1.9,guide_loss_db_cm=.03):
    amp=10**(-gate_loss_db/20)
    loop=10**(-guide_loss_db_cm*((TP*MM_PS-gate_mm)/10)/20)
    def window(stage,branch,y,mode):
        if branch==0:return y
        shift=branch*TP/stage.B
        t=(np.arange(stage.ns)+.5)*TP/stage.ns
        c0,s0=scatter(t,shift,edge_ps,er)
        c1,s1=scatter(t+TP,shift,edge_ps,er)
        weight=np.where(t<shift,amp**2*loop*s0*s1,amp*c0)
        return weight*y
    return window


def impulse_audit(edge_ps,gate_loss_db,ns=2560):
    """Four 40 ps frames; report wrong-slot leakage before a common shutter."""
    t=(np.arange(ns)+.5)*TP/ns
    ans=[]
    amp=10**(-gate_loss_db/20)
    loop=10**(-(TP*MM_PS-1.9)*.03/10/20)
    rg=np.random.default_rng(36117)
    field=np.fft.ifft(rg.normal(size=(128,64))+1j*rg.normal(size=(128,64)),n=ns)*ns
    for s in (10.,20.,30.):
        stored=np.zeros_like(field);pulses=[]
        for lap in range(4):
            c,d=scatter(t+TP*lap,s,edge_ps,40.)
            x=field if lap==0 else np.zeros_like(field)
            y=amp*(c*x+d*stored)
            stored=amp*loop*(d*x-c*stored)
            pulses.append(y)
        z=np.concatenate(pulses,axis=1);i0=int(ns*s/TP)
        y=z[:,i0:i0+ns]
        w=make_window(edge_ps,gate_loss_db)(type('S',(),dict(B=4,ns=ns)),int(s/10),field,None)
        np.testing.assert_allclose(y,np.roll(w,-i0,axis=1),rtol=1e-13,atol=1e-12)
        outside=np.sum(abs(z)**2,axis=1)/np.sum(abs(y)**2,axis=1)-1
        ans.append(dict(shift_ps=s,mean_wrong_slot_over_in_slot=float(np.mean(outside)),
                        largest_wrong_slot_over_in_slot=float(np.max(outside)),
                        mean_residual_light_after_four_frames=float(np.sum(abs(stored)**2)/np.sum(abs(field)**2))))
    return ans


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--edge',type=float,default=1.5)
    parser.add_argument('--gate-loss',type=float,default=.03)
    parser.add_argument('--calls',type=int,default=96)
    parser.add_argument('--seeds',type=int,nargs='+',default=[101,36117,9026,9283])
    args=parser.parse_args()
    handoff.window=make_window(args.edge,args.gate_loss)
    out=HERE/f'register-{args.edge:g}ps-{args.gate_loss:g}dB-{args.calls}calls.json'
    data=dict(physical_layout=layout(),optical_switch_edge_ps=args.edge,per_traversal_gate_loss_db=args.gate_loss,
              extinction_db=40,impulse_audit=impulse_audit(args.edge,args.gate_loss),loaded_cases=[])
    for seed in args.seeds:
        r=handoff.simulate(seed,4.,False,calls=args.calls,margin=(.26,.29))
        data['loaded_cases'].append(r)
        out.write_text(json.dumps(data,indent=2)+'\n')
