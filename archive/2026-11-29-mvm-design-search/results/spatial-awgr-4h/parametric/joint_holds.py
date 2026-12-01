"""Freeze a physical guide and passive width from prior simulation before replaying independent matrices."""
from dataclasses import replace
from itertools import product
from datetime import datetime,timezone
import argparse
import json
import numpy as np
from joint_edge import HERE,OPA,RestoredBank,MaterialBanks,ModalCoupon,measure

def pick(spec,file):
    if file.exists():return json.loads(file.read_text())
    src,kind,reg,rank=spec
    src=HERE/src
    trials=[j for j in map(json.loads,src.open()) if 'result'in j and j.get('id',[0,0,'','',0])[2:5]==[kind,reg,int(rank)]]
    if not trials:raise ValueError('No preceding physical test matches the selection.')
    x=trials[0];r=x['result'];q=x['physical']
    choice=dict(utc=datetime.now(timezone.utc).isoformat(),source=src.name,source_key=x['id'],config=r['config'],opa=r['opa'],
                physical=q,d=r['logical_coordinates_per_mode'],edge=r['native_basis']['edge_ps'],fit=r['digital_model_probes_per_matrix']-
                r['config'].get('code_fit_steps',0)*min(r['n'],r['config'].get('code_fit_inputs',64)))
    file.write_text(json.dumps(choice,indent=1)+'\n');return choice

def main():
    p=argparse.ArgumentParser();p.add_argument('--setting',nargs=4,default=['joint68-long-support-joint-powered.jsonl','matrix-fit-high','TE01-optimistic','0'])
    p.add_argument('--name',default='joint-hold');p.add_argument('--seeds',type=int,nargs='+',default=[957581,729037]);p.add_argument('--calls',default=96,type=int)
    p.add_argument('--modes',nargs='+',default=['resident','fresh']);a=p.parse_args()
    fixed=pick(a.setting,HERE/(a.name+'-settings.json'));out=HERE/(a.name+'-heldout.jsonl')
    done={tuple(z['id']) for z in map(json.loads,out.open())} if out.exists() else set()
    for seed,mode in product(a.seeds,a.modes):
        key=(seed,mode)
        if key in done:continue
        c=fixed['config'].copy();q=fixed['physical'];coupon=ModalCoupon(**q['coupon']);o=OPA(**fixed['opa']);row=dict(id=key)
        if mode=='return':c.update(return_db=2.3,lock_return_phase=True);o=replace(o,return_db=2.3)
        if mode=='no-model-probes':c['code_fit_steps']=0
        class MaterialAdapter(MaterialBanks):
            def __init__(self,c,W,device):super().__init__(c,W,device,coupon=coupon)
        class MaterialRestorer(RestoredBank,MaterialAdapter):pass
        calls=min(8,a.calls) if mode=='fresh' else a.calls
        try:
            with np.errstate(over='raise',invalid='raise'):
                r=measure(c,q['geometry'],o,None,fixed['d'],fixed['edge'],seed,calls,fit=fixed['fit'] if mode!='no-model-probes' else 0,
                          engine=MaterialRestorer,fresh=mode=='fresh')
            row['result']=r;json.dumps(row,allow_nan=False)
        except (ValueError,ArithmeticError) as exc:row['failure']=str(exc)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__': main()
