"""Retain the selected native dimension, routing and gain plan on a newly sized modal coupon and solved passive return."""
from dataclasses import replace
from datetime import datetime,timezone
from itertools import product
from time import sleep,time
import argparse,json
import numpy as np
from joint_edge import HERE,OPA,RestoredBank,MaterialBanks,ModalCoupon,measure,fixture

def main():
    p=argparse.ArgumentParser();p.add_argument('--name',default='spatial-material');p.add_argument('--h',type=int,default=3);p.add_argument('--d',type=int,default=64)
    p.add_argument('--source',default='joint-spatial-final.json');p.add_argument('--calls',type=int,default=12);p.add_argument('--ranks',type=int,nargs='+',default=[0,1]);p.add_argument('--seeds',nargs='+',type=int,default=[477389])
    p.add_argument('--regimes',nargs='+',default=['TE01-optimistic','TE01-moderate']);p.add_argument('--modes',nargs='+',default=['matched','higher-gain','fitted','fitted-high'])
    a=p.parse_args();end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    q=json.loads((HERE/f'spatial-{a.h}x{a.d}-fixed.json').read_text())['setting'];h,L,F,g,pitch=q['site']
    anchor=next(z for z in map(json.loads,(HERE.parent/'fabric/joint-guarded-material.jsonl').open()) if z['index']==['joint-wide-guards=2,2,64,1,25','TE01-optimistic',0,'locked',554719,12,96,'dense'])
    wire=HERE/a.source;out=HERE/(a.name+'.jsonl');seen={tuple(z['id']) for z in map(json.loads,out.open())} if out.exists() else set()
    for seed,reg,rank,mode in product(a.seeds,a.regimes,a.ranks,a.modes):
        key=(seed,h,a.d,reg,rank,mode)
        if key in seen:continue
        tag=f'{h}-{L}-{F}-{pitch:g}-{reg}'
        while time()<end and (not wire.exists() or tag not in json.loads(wire.read_text())):sleep(12)
        if time()>=end:break
        row=dict(id=key)
        try:
            w=fixture(anchor,F,L,pitch,reg,g,rank,seed,wire.name,h=h)
            coupon=ModalCoupon(**w['coupon']);c=dict(w['result']['config'],**q['opts']);o=OPA(**q['o'])
            if mode in ('higher-gain','fitted-high'):c.update(gain_db=29.1,cap_db=31.,bright=83000)
            if mode.startswith('fitted'):c.update(code_fit_steps=1,code_fit_inputs=48,code_fit_target_db=.16)
            class MaterialCore(MaterialBanks):
                def __init__(self,c,W,device):super().__init__(c,W,device,coupon=coupon)
            class R(RestoredBank,MaterialCore):pass
            with np.errstate(over='raise',invalid='raise'):
                r=measure(c,w['geometry'],o,None,q['d'],q['edge'],seed,a.calls,fit=q['fit'],fresh=mode=='fresh',engine=R)
            row.update(result=r,physical={k:v for k,v in w.items() if k!='result'});json.dumps(row,allow_nan=False)
        except (ArithmeticError,ValueError,KeyError,IndexError) as exc:row['failure']=str(exc)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
