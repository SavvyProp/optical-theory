"""Four physical reciprocal matrix guides share eight independent pump directions, with two powered egress guides."""
from itertools import product
from datetime import datetime,timezone
import argparse,json,time
import numpy as np
from joint_edge import HERE,OPA,RestoredBank,MaterialBanks,ModalCoupon,fixture,measure
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='duplex-powered');ap.add_argument('--calls',default=12,type=int)
    ap.add_argument('--lengths',type=float,nargs='+',default=[1.9,11.,16.]);ap.add_argument('--seeds',nargs='+',type=int,default=[408011]);ap.add_argument('--modes',nargs='+',default=['higher','predistort','direct','fresh'])
    a=ap.parse_args();p=HERE.parent/'fabric';q=json.loads((HERE/'pilot-stationary-edge-settings.json').read_text())['cases']['0']
    base=next(z for z in map(json.loads,(p/'joint-guarded-material.jsonl').open()) if z['index']==['joint-wide-guards=2,2,64,1,25','TE01-optimistic',0,'locked',554719,12,96,'dense'])
    src=next(z for z in map(json.loads,(p/'equalized-material-validation-96.jsonl').open()) if 'result'in z)['result']['config']
    out=HERE/(a.name+'.jsonl');done={tuple(z['id']) for z in map(json.loads,out.open())} if out.exists() else set()
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    for seed,mode,le in product(a.seeds,a.modes,a.lengths):
        if time.time()>=end:break
        key=(seed,mode,le)
        if key in done:continue
        row=dict(id=key);gate_voltage=22./le
        try:
            over={k:v for k,v in src.items() if k.startswith('contra_') or k in ['counterpropagating','physical_duplex_fixture','counterprop_pairing']}
            over.update(counterpropagating=True,material_gate_mm=le,material_clock_ps=(160 if le<=11 else 200))
            w=fixture(base,68,2,25.,'TE01-optimistic',1,0,seed,'joint-coded-wide.json',h=2,overrides=over)
            c=dict(w['result']['config'],**q['opts']);o=OPA(**q['o']);geo=w['geometry']
            c.update(fit_guard=2,gain_db=28.3,bright=72000);coupon=ModalCoupon(**w['coupon'])
            if le>1.9:
                extra=.015*(le-1.9)
                for k in ['lap_db','idler_db','last_signal_return_db','last_idler_return_db']:c[k]+=extra
            if mode=='predistort':c.update(code_fit_steps=1,code_fit_inputs=48,code_fit_target_db=.13)
            class Core(MaterialBanks):
                def __init__(self,c,W,device):super().__init__(c,W,device,coupon=coupon)
            class Restoration(RestoredBank,Core):pass
            with np.errstate(over='raise',invalid='raise'):
                r=measure(c,geo,o,None,64,q['edge'],seed,a.calls,fit=q['fit'] if mode!='direct' else 0,fresh=mode=='fresh',engine=Restoration)
            for s in r['layers']:
                s['electrode_22Vmm_65pct_fj']=(s['weight_pump_pj']+s['restoration_pj']+s['gate_pj']*gate_voltage**2/.65)*1000/r['n']**2
            r['mac_per_synchronous_two_directional_guide_use']=r['n']**2/(geo['physical_guides']*geo['visits_per_guide'])
            row.update(result=r,physical={k:v for k,v in w.items() if k!='result'},Vpi_V=gate_voltage);json.dumps(row,allow_nan=False)
        except (KeyError,ValueError,ArithmeticError) as ex:row['failure']=str(ex)
        row['utc']=datetime.now(timezone.utc).isoformat()
        with out.open('a') as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
