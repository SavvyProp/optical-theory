"""Replay the compact coded MVM using a guide selected for its exact 68-tooth grid and 34 physical visits."""
from dataclasses import replace
from datetime import datetime,timezone
from functools import partial
import argparse
import json
import sys
import numpy as np
from stationary_edge import HERE,OPA,RestoredBank,setup,measure
from stationary_material import MaterialBanks,ModalCoupon,Coupon,price
from stationary_cards import calc,geom_arrays
from stationary_returns import synthesize
from return_lp import synthesize_lp

def load_cards(F,pitch,V,material,seg,base):
    file=HERE/f'card-{F}-{pitch:g}-{V}-{material}-{seg}.json'
    if file.exists():return json.loads(file.read_text())
    z=calc(F,pitch,V,material,seg,base);file.write_text(json.dumps(z,indent=1)+'\n');return z

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',default='pilot');p.add_argument('--batch',default='physical')
    p.add_argument('--index',type=int,default=0);p.add_argument('--calls',type=int,default=16)
    p.add_argument('--seeds',type=int,nargs='+',default=[724819]);p.add_argument('--ranks',nargs='+',type=int,default=[0,1])
    p.add_argument('--materials',nargs='+',default=['TE01-optimistic','TE01-moderate','type-II-projected','type-II-measured-loss'])
    p.add_argument('--segments',nargs='+',default=['optimized-one']);p.add_argument('--returns',nargs='+',default=['ideal-delay','same-etch','two-etch'])
    a=p.parse_args();plan=json.loads((HERE/(a.source+'-stationary-edge-settings.json')).read_text())['cases'][str(a.index)]
    h,L,F,g,pitch=plan['site'];base=geom_arrays();out=HERE/(a.batch+'-coded-material.jsonl')
    seen={tuple(x['id']) for x in map(json.loads,out.open())} if out.exists() else set()
    for seed in a.seeds:
        for ra in a.ranks:
            for retmode in a.returns:
                for material in a.materials:
                    for seg in a.segments:
                        key=(seed,ra,retmode,material,seg)
                        if key in seen:continue
                        row=dict(id=key,calls=a.calls)
                        try:
                            cards=load_cards(F,pitch,F//L,material,seg,base)
                            if len(cards)<=ra:raise ValueError('No such admissible active geometry on this grid.')
                            card=cards[ra];v=card['coupon'];coupon=ModalCoupon(**v) if 'ng_high' in v else Coupon(**v)
                            c,geo=setup(h,L,F,g,pitch,'locked',opts=plan['opts']);returned=None
                            if retmode!='ideal-delay':
                                ix=card['geometry_index']
                                if ix is None:raise ValueError('No cross-polarized closed-ring dispersion design for this coupon.')
                                args=(ix,card['reverse'],coupon.length_mm,coupon.segments,F,pitch,c['clock_ps'],c['gate_length'])
                                second=retmode=='two-etch'
                                returned=synthesize_lp(*args,allow_second_etch=second)
                                if returned is None:returned=synthesize(*args,allow_second_etch=second)
                                if returned is None:raise ValueError('No positive-length common return for this grid and clock.')
                                c.update(return_signal_gdd_ps2=returned['signal_gdd_ps2'],return_idler_gdd_ps2=returned['idler_gdd_ps2'])
                            geom=price(geo,coupon,returned);row.update(material_card=card,return_shape=returned,occupied_matrix_area=geom['area_mm2'])
                            class MaterialAdapter(MaterialBanks):
                                def __init__(self,config,W,device):super().__init__(config,W,device,coupon=coupon)
                            class MaterialRestorer(RestoredBank,MaterialAdapter):pass
                            with np.errstate(over='raise',invalid='raise'):
                                z=measure(c,geom,OPA(**plan['o']),None,plan['d'],plan['edge'],seed,a.calls,fit=plan['fit'],engine=MaterialRestorer)
                            json.dumps(z,allow_nan=False);row['result']=z
                        except (ValueError,KeyError,ArithmeticError) as ex:row['failed']=str(ex)
                        row['utc']=datetime.now(timezone.utc).isoformat()
                        with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
