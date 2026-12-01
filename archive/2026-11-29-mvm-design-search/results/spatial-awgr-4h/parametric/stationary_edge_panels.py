"""Freeze the compact redundant-code architecture and replay new dense matrices and physical conditions."""
from dataclasses import replace
from datetime import datetime,timezone
import argparse
import json
import time
import numpy as np
from stationary_edge import HERE,OPA,setup,measure

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='pilot');ap.add_argument('--batch',default='qualification')
    ap.add_argument('--ids',nargs='+',type=int,default=[0,1]);ap.add_argument('--seeds',nargs='+',type=int,default=[840611,678239,750037])
    ap.add_argument('--modes',nargs='+',default=['96','fresh']);ap.add_argument('--calls',type=int,default=96);a=ap.parse_args()
    setfile=HERE/(a.name+'-stationary-edge-settings.json')
    if not setfile.exists():
        cases={str(x['i']):{k:x[k] for k in ['group','site','opts','o','d','edge','fit']} for x in
               map(json.loads,(HERE/'stationary-edge-trials.jsonl').open()) if x['i'] in a.ids and 'result' in x}
        if len(cases)!=len(a.ids):raise ValueError('Requested training cases have not completed')
        setfile.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),cases=cases),indent=1)+'\n')
    cases=json.loads(setfile.read_text())['cases'];out=HERE/(a.name+'-'+a.batch+'-stationary-edge.jsonl')
    done={tuple(z['id']) for z in map(json.loads,out.open())} if out.exists() else set()
    for seed in a.seeds:
        for mode in a.modes:
            for ix in a.ids:
                key=(ix,mode,seed)
                if key in done:continue
                obj=cases[str(ix)];h,L,F,g,pitch=obj['site'];d=obj['d'];opt=obj['opts'].copy();o=OPA(**obj['o'])
                reg='port-proxy' if 'port-proxy' in obj['group'] else 'locked';fit=obj['fit'];kind='dense';calls=a.calls
                if mode=='fresh':calls=min(20,calls)
                if mode=='fresh-chip-only':calls=min(20,calls);fit=0
                if mode=='archive':opt['slope']=.008
                if mode=='return':opt.update(return_db=4.5,external_return_gdd_ps2=.035,lock_return_phase=True);o=replace(o,return_db=4.5,return_gdd_ps2=.12)
                if mode=='device-stress':reg='port-proxy';o=replace(o,eta_shg_Wcm2=o.eta_shg_Wcm2*.5,return_db=3.,reference_phase_rad=.1)
                if mode=='grid':
                    opt.update(fs=8*F,slices=6,adaptive_rk=True,rk_substeps=2);o=replace(o,slices=9,steps_per_slice=6)
                if mode=='AWGR':g=2 if L>=2 else 1
                if mode=='ordinary':F=d
                if mode=='chip-only':fit=0
                if mode in ('orthogonal','identity','rank-half','rank-one','sparse','permutation','householder'):kind=mode
                if mode in ('input-quarter','input-half','input-double'):opt['input_amplitude']={'input-quarter':.25,'input-half':.5,'input-double':2.}[mode]
                probe=mode if mode in ('complete-basis','legal-focus') else 'random'
                if probe=='complete-basis':calls=h*d;kind='orthogonal'
                if mode=='locked-reference':o=replace(o,reference_phase_rad=.012)
                if mode in ('trim-0p07','trim-0p13'):
                    o=replace(o,pump_excess_db=o.pump_excess_db+(.07 if mode=='trim-0p07' else .13))
                if mode=='slow-shutter':opt.update(output_shutter_ps=6.,restorer_read_margin_ps=3.5)
                if mode=='source-bright':opt['bright']=180000
                start=time.time();row=dict(id=key)
                try:
                    c,geo=setup(h,L,F,g,pitch,reg,opts=opt)
                    life=384 if mode=='resident384' else (max(calls,96) if probe=='complete-basis' else 96)
                    with np.errstate(over='raise',invalid='raise'):r=measure(c,geo,o,None,d,obj['edge'],seed,calls,fit=fit,fresh=mode.startswith('fresh'),kind=kind,probe=probe,weight_life=life)
                    json.dumps(r,allow_nan=False);row['result']=r
                except (ArithmeticError,ValueError,KeyError) as ex:row['failed']=str(ex)
                row.update(seconds=time.time()-start,utc=datetime.now(timezone.utc).isoformat())
                with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
