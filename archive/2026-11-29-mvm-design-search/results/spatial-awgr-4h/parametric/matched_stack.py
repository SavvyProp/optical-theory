"""One physical return, programmable modal coupon, finite RF drive and pumped egress on an identical clock."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
from unittest.mock import patch
from itertools import product
import argparse,json,time
import numpy as np
from joint_edge import HERE,fixture,OPA,MaterialBanks,ModalCoupon,RestoredBank,measure
import joint_replay
from stationary_run import setup
from rf_drive import Electrode,platform

def main():
    p=argparse.ArgumentParser();p.add_argument('--name',default='matched-stack128');p.add_argument('--n',type=int,default=128);p.add_argument('--calls',type=int,default=8)
    p.add_argument('--cells',nargs='+',default=['9,2,240,2','7,2,200,2','11,2,240,2','10,1,200,2','13,1,280,2','14,2,320,2','7,1,160,2'])
    p.add_argument('--seeds',nargs='+',type=int,default=[729839]);p.add_argument('--modes',nargs='+',default=['fixed','predistort','exterior','fiber-priced'])
    a=p.parse_args();end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    if a.n==128:
        q=json.loads((HERE/'pilot-stationary-edge-settings.json').read_text())['cases']['0'];table='joint-coded-wide.json';h=2;g=1
    elif a.n==192:
        q=json.loads((HERE/'spatial-3x64-fixed.json').read_text())['setting'];table='joint-spatial-final.json';h=3;g=2
    else:raise ValueError('No matched spatial plan at this width.')
    anchor=next(z for z in map(json.loads,(HERE.parent/'fabric/joint-guarded-material.jsonl').open()) if z['index']==['joint-wide-guards=2,2,64,1,25','TE01-optimistic',0,'locked',554719,12,96,'dense'])
    h,L,F,g,pitch=q['site'];out=HERE/(a.name+'.jsonl');done={tuple(z['id']) for z in map(json.loads,out.open())} if out.exists() else set()
    for seed,mode,cell in product(a.seeds,a.modes,a.cells):
        if time.time()>=end:break
        le,k,clock,streams=map(int,cell.split(','));key=(seed,a.n,cell,mode);row=dict(id=key)
        if key in done:continue
        try:
            drive=Electrode(length=le,group=k,vpi_length=23.,skin=.26,bw=110.,prop_db_cm=.15);ctl=dict(material_gate_mm=le,material_clock_ps=clock)
            def forced(*arg,**kw):return setup(*arg,**dict(kw,streams=streams))
            with patch.object(joint_replay,'setup',forced):w=fixture(anchor,F,L,pitch,'TE01-optimistic',g,0,seed,table,h=h,overrides=ctl)
            coupon=ModalCoupon(**w['coupon']);c=dict(w['result']['config'],**q['opts']);o=OPA(**q['o']);geo=w['geometry']
            geo['gate_length_mm']=le;z=platform(drive,c,geo)
            if not z['schedule_margin_ok']:raise ValueError('Finite common RF aperture violates the dark guard.')
            loss=max(0,le-1.9)*drive.prop_db_cm/10
            for name in ('lap_db','idler_db','last_signal_return_db','last_idler_return_db'):c[name]+=loss
            iso=z['conservative_plateau_isolation_db'];c.update(port_db=c['port_db']+z['extra_port_loss_db'],edge_ps=z['edge_ps'],
                output_shutter_ps=z['edge_ps'],restorer_read_margin_ps=max(1.8,z['edge_ps']/2),reset_db=min(c['reset_db'],iso),
                output_shutter_er_db=min(c['output_shutter_er_db'],iso),read_extinction_db=iso,fit_guard=2,
                gain_db=28.3 if a.n==128 else 29.2,bright=72000 if a.n==128 else 83000)
            if mode=='predistort':c.update(code_fit_steps=1,code_fit_inputs=48,code_fit_target_db=.13)
            if mode=='exterior':c.update(fit_guard=6)
            if mode=='fiber-priced':c.update(return_db=2.3,fiber_gdd_compensation=0.,lock_return_phase=True);o=replace(o,return_db=2.3)
            z=platform(drive,c,geo);row.update(driver=z,electrode=asdict(drive),guide=w['coupon'],passive=w['physical_return'])
            class Core(MaterialBanks):
                def __init__(self,c,W,device):super().__init__(c,W,device,coupon=coupon)
            class Pumped(RestoredBank,Core):pass
            with np.errstate(over='raise',invalid='raise'):r=measure(c,geo,o,None,q['d'],q['edge'],seed,a.calls,fit=q['fit'],engine=Pumped,fresh=mode=='fresh')
            for s in r['layers']:s['including_RF_driver_fj']=1000*(s['weight_pump_pj']+s['restoration_pj']+z['driver_wall_pj_vector'])/r['n']**2
            row.update(result=r,combined_occupied_mm2=r['occupied_optical_mm2']+z['deskew_area_mm2']);json.dumps(row,allow_nan=False)
        except (ValueError,KeyError,ArithmeticError) as exc:row['failure']=str(exc)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
