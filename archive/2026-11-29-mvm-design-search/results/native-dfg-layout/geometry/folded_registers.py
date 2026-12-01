"""Antiparallel EO devices with nested, separate 180-degree optical wrap arms."""
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
MM_PS=.299792458/2.2


def folded(shift,common=36.,gate=4.,pitch=.015,bend=.25,edge=.05):
    # Both return arms originate at one x coordinate with opposite-direction gates.
    # Nest inner and outer arms so neither has a planar crossing.
    short=(common-shift)*MM_PS
    long=short+40*MM_PS
    yin,yout=2*bend+pitch,2*bend+2*pitch
    outer_r=bend+pitch
    inner_straight=(short-math.pi*bend)/2
    outer_straight=(long-math.pi*outer_r)/2
    if min(inner_straight,outer_straight)<0: raise ValueError('Negative hairpin straight')
    width=gate+outer_straight+outer_r+2*edge
    height=yin+.25+2*edge
    return dict(shift_ps=shift,common_release_ps_excluding_two_gates=common,gate_mm=gate,
                feedback=False,inner_u_radius_mm=bend,outer_u_radius_mm=outer_r,
                short_arm_mm=short,long_arm_mm=long,one_way_short_straight_mm=inner_straight,
                one_way_long_straight_mm=outer_straight,device_center_separation_mm=yin,
                width_mm=width,height_mm=height,area_mm2=width*height,
                # Straight gates each have 0.25mm width. Outer center traces lie at +/-pitch/2 about their centers.
                group_latency_ps_at_first_branch_to_release=common+2*gate/MM_PS)


if __name__=='__main__':
    rows=[folded(s) for s in (10.,20.,30.)]
    (HERE/'folded-registers.json').write_text(json.dumps(dict(branches=rows,
            total_three_gate_pair_tiles_mm2=sum(v['area_mm2'] for v in rows),
            passive_bypass_A_mm=36*MM_PS+8),indent=2)+'\n')
