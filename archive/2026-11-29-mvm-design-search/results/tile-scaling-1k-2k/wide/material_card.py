"""Test the archive's optimistic TE0/TE1 active cross-sections on an actual return of this comb and clock."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
MODELS=HERE.parents[1]/'spatial-awgr-4h'/'fabric'
sys.path.insert(0,str(MODELS))
from stationary_cards import calc,geom_arrays
from return_lp import synthesize_lp

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('teeth',type=int)
    parser.add_argument('pitch',type=float)
    parser.add_argument('visits',type=int)
    parser.add_argument('clock',type=float)
    parser.add_argument('out',type=Path)
    parser.add_argument('--support',type=float,default=1.)
    parser.add_argument('--gate',type=float,default=1.9)
    args=parser.parse_args()
    f,p,v,c=args.teeth,args.pitch,args.visits,args.clock
    cards=calc(f,p,v,'TE01-optimistic','optimized-one',geom_arrays())
    candidates=[]
    for card in cards:
        coupon=card['coupon']
        for multi in (False,True):
            ret=synthesize_lp(card['geometry_index'],card['reverse'],coupon['length_mm'],coupon['segments'],f,p,c,args.gate,allow_second_etch=multi,support_ratio=args.support)
            if ret is None:continue
            transitions=len(ret['width_segments'])+1
            added=.010*transitions+.015*max(0,ret['etch_tiers']-1)
            score=card['net_after_native_visits_slope_per_pJ']*10**(-added*v/10)/(1+(ret['max_group_curvature_phase_rad']*v)**2)
            candidates.append((score,dict(card=card,return_shape=ret,extra_return_db=added)))
    if not candidates:
        args.out.write_text(json.dumps(dict(teeth=f,pitch=p,visits=v,clock=c,gate_mm=args.gate,support_ratio=args.support,
            active_table_size=len(geom_arrays()[0]),active_finalists=len(cards),solved_routes=0,
            rejected='No positive-length passive return with the required modal support and two timing equations among these finalists.'),indent=2)+'\n')
        return
    best=max(candidates,key=lambda item:item[0])[1]
    out=dict(teeth=f,pitch=p,visits=v,clock=c,gate_mm=args.gate,support_ratio=args.support,active_table_size=len(geom_arrays()[0]),
             active_finalists=len(cards),solved_routes=len(candidates),card=best['card'],
             extra_return_db=best['extra_return_db'])
    out['return']=best['return_shape']
    args.out.write_text(json.dumps(out,indent=2)+'\n')
    print(f,p,v,out['card']['raw_uniform_slope_per_pJ'],out['card']['weakest_field'],out['extra_return_db'],flush=True)
if __name__=='__main__': main()
