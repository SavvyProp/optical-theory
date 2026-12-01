"""Matched replanning with a realizable two-switch guard and finite merge edge.

The first 2x2 sends part of the head into the long arm. The second 2x2 selects
the short-arm body then the returning head. Long-short group delay is 40 ps.
For conservatism, keep the full 0.30 dB lumped base guard loss and add the
differential long-arm loss on top. The second switch excess insertion is covered
by the 0.30 dB common budget, not additionally charged outside it.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.special import ndtr

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'results/native-dfg-15min/compiler'))
from handoff import simulate
from study import tap_guard

NG=2.2
MM_PER_PS=.299792458/NG
DIFFERENTIAL_MM=40*MM_PER_PS


def merger(field,h,up,edge,jitter,taploss):
    original=tap_guard(field,h,up,edge,jitter,taploss)
    if not h:
        return original
    count=field.shape[1]
    t=(np.arange(count+h*up)+.5)*40/count
    leak=np.arctan(.01)
    angle=leak+(np.pi/2-2*leak)*ndtr((t-40-jitter)*2.563103/edge)
    scale=np.where(t<40,np.cos(angle),np.sin(angle)*10**(-.03*DIFFERENTIAL_MM/10/20))
    return original*scale


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--reference-ring-gates',action='store_true')
    reference=parser.parse_args().reference_ring_gates
    db=.2 if reference else .2-(.03-10*math.log10(1-1e-4)-.012)
    output=HERE/('two_gate_guard_reference.jsonl' if reference else 'two_gate_guard.jsonl')
    with output.open('w') as f, patch('study.tap_guard',merger):
        for gain,margin in ((29.,(.26,.29)),(28.5,(.34,.61))):
            for seed in (9026,9283,101,36117):
                row=simulate(seed,4.,False,calls=96,margin=margin,gain_db=gain,lap_extra=db)
                row.update(native_gates_per_ring=2 if reference else 1,guard_switches=2,guard_merge_extinction_db=40,guard_merge_edge_ps=1.5,
                    differential_arm_mm=DIFFERENTIAL_MM,extra_long_arm_loss_db=.03*DIFFERENTIAL_MM/10)
                f.write(json.dumps(row,allow_nan=False)+'\n')
                f.flush()
