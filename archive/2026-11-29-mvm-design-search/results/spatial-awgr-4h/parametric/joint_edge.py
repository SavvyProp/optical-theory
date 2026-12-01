"""Coded optical restoration on the same physically dimensioned guide, return and route as the material comparison."""
from dataclasses import replace
from datetime import datetime,timezone
from unittest.mock import patch
import argparse
import json
import time
import numpy as np
from stationary_edge import HERE,RestoredBank,OPA,measure
from stationary_material import MaterialBanks,ModalCoupon
from joint_replay import evaluate,bk

def fixture(anchor,F,L,pitch,material,g,rank,seed,coded_table,h=2,overrides=None):
    c=anchor['result']['config']
    if F==64:
        src=HERE.parent/'fabric/joint-wide-guards.json'
    else:src=HERE/coded_table
    if not src.exists():raise FileNotFoundError(src.name)
    doc=json.loads(src.read_text());tag=f'{h}-{L}-{F}-{pitch:g}'
    if tag+'-'+material not in doc:raise KeyError('Requested physical material card is not ready.')
    names=['port_db','isolation_db','xt_db','facet_offset','facet_jitter','terminal_s_leak_db','output_shutter_ps',
           'return_jitter_fs','lap_phase','ret_phase','retime_extracted_guides','fiber_gvd_ps2_per_km','pump_fiber_ng',
           'pump_onsite_return_ps','lock_return_phase','fiber_gdd_compensation','pump_return_jitter_fs','external_gdd_drift_ps2',
           'as_built_common_fs','as_built_signal_fs','as_built_idler_fs','temperature_common_fs','temperature_signal_fs','temperature_idler_fs',
           'static_group_delay_trim_fs','physical_final_return','output_shutter_er_db','through_gate_and_ports_db','physical_passive_loss_db_cm']
    opts={k:c[k] for k in names if k in c}
    opts.update(lap_db=c['lap_db']-anchor['phase_and_loss']['passive_shape_transitions_additional_db'],
                idler_db=c['idler_db']-anchor['phase_and_loss']['passive_shape_transitions_additional_db'])
    opts.update(overrides or {})
    with patch.object(bk,'replay',lambda c,*args,**kw:dict(config=c)):
        return evaluate(tag,doc,material,rank,g,'locked',seed,2,96,opts,'dense',src.name+'#'+tag)

def main():
    p=argparse.ArgumentParser();p.add_argument('--widths',nargs='+',type=int,default=[64])
    p.add_argument('--rank',type=int,default=0);p.add_argument('--batch',default='initial');p.add_argument('--calls',type=int,default=12)
    p.add_argument('--cases',nargs='+',default=['retuned','direct','redundant','higher-gain','stress','fresh'])
    p.add_argument('--materials',nargs='+',default=['TE01-optimistic','TE01-moderate']);p.add_argument('--seeds',nargs='+',type=int,default=[525781])
    p.add_argument('--coded-table',default='joint-coded-grids.json')
    a=p.parse_args();anchor=next(z for z in map(json.loads,(HERE.parent/'fabric/joint-guarded-material.jsonl').open()) if
            z['index']==['joint-wide-guards=2,2,64,1,25','TE01-optimistic',0,'locked',554719,12,96,'dense'])
    plan=json.loads((HERE/'pilot-stationary-edge-settings.json').read_text())['cases']['0']
    out=HERE/(a.batch+'-joint-powered.jsonl');done={tuple(z['id']) for z in map(json.loads,out.open())} if out.exists() else set()
    for seed in a.seeds:
        for F in a.widths:
            for kind in a.cases:
                for reg in a.materials:
                    key=(seed,F,kind,reg,a.rank)
                    if key in done:continue
                    t=time.time();g=2 if kind=='AWGR' else 1;row=dict(id=key)
                    try:
                        q=fixture(anchor,F,2,25.,reg,g,a.rank,seed,a.coded_table)
                        c=q['result']['config'].copy()
                        c.update(plan['opts']);c.update(model_fit=0,fit_guard=0,return_db=anchor['result']['config']['return_db'])
                        d=64 if F in (64,68) else 96
                        if kind=='redundant' and F==64:d=56
                        o=OPA(**plan['o']);fit=plan['fit']
                        if kind=='direct':fit=0
                        if kind=='higher-gain':c.update(gain_db=28.3,bright=65000)
                        if kind=='more-guard':c['fit_guard']=5
                        if kind in ('matrix-fit','matrix-fit-high','matrix-fit-full','matrix-fit-return'):
                            c.update(code_fit_steps=1 if kind!='matrix-fit-full' else 2,code_fit_inputs=64 if kind!='matrix-fit-full' else 128,
                                     code_fit_target_db=.15,fit_guard=2)
                            if kind=='matrix-fit-high':c.update(gain_db=28.3,bright=72000)
                            if kind=='matrix-fit-return':c.update(return_db=3.);o=replace(o,return_db=3.)
                        if kind=='stress':
                            c.update(return_db=3.,pump_return_jitter_fs=5.);o=replace(o,reference_phase_rad=.065,eta_shg_Wcm2=o.eta_shg_Wcm2*.8)
                        coupon=ModalCoupon(**q['coupon'])
                        class MaterialAdapter(MaterialBanks):
                            def __init__(self,c,W,device):super().__init__(c,W,device,coupon=coupon)
                        class MaterialRestorer(RestoredBank,MaterialAdapter):pass
                        with np.errstate(over='raise',invalid='raise'):r=measure(c,q['geometry'],o,None,d,plan['edge'],seed,a.calls,
                                fit=fit,engine=MaterialRestorer,fresh=kind=='fresh')
                        json.dumps(r,allow_nan=False);row.update(result=r,physical={k:v for k,v in q.items() if k!='result'})
                    except (ValueError,KeyError,ArithmeticError) as ex:row['failed']=str(ex)
                    row.update(seconds=time.time()-t,utc=datetime.now(timezone.utc).isoformat())
                    with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
