"""Freeze short-training selections once, then compare restoration on independent matrices."""
import argparse
from dataclasses import asdict,replace
from datetime import datetime,timezone
from functools import partial
import json
from pathlib import Path
import sys
import time
import warnings
import numpy as np
HERE=Path(__file__).resolve().parent
for sub in ['modes','parametric','gain-sharing']:sys.path.insert(0,str(HERE.parent/sub))
from ring import Ring,Config,replay
from electrical import gate_schedule
from restorer import Parametric,UnfilteredPump,OPA,run
from serial_pump import Chain,run_chain
from dual import Polarization,run as run_pol

class SameCodeSOA(Parametric):
    amplify=Ring.amplify

def freeze(path,groups):
    if path.exists():return json.loads(path.read_text())
    plan={'frozen_utc':datetime.now(timezone.utc).isoformat(),'selection':'Lowest preexisting short-training score inside each declared width, encoding and brightness group. No holdouts used.','cases':{}}
    for track,name in [('raw','parametric/refined-status.json'),('serial','parametric/serial-status.json'),('pol','gain-sharing/status.json')]:
        s=json.loads((HERE.parent/name).read_text())['elite']
        for key,obj in s.items():
            if not key.startswith(tuple(str(x)+'-' for x in groups)):continue
            if track=='pol' and key.split('-',1)[-1] not in ('low-loss','device-noise'):continue
            elite=obj[0] if isinstance(obj,list) else obj
            plan['cases'][track+'-'+key]=dict(track=track,source=name,group=key,**elite)
    path.write_text(json.dumps(plan,indent=1)+'\n');return plan

def evaluate(case,condition,seed):
    track=case['track'];c=Config(**case['c']);o=OPA(**case['o']) if track!='pol' else None
    ch=Chain(**case['chain']) if track=='serial' else None
    pol=Polarization(**case['pol']) if track=='pol' else None
    calls=96;kind='dense';paired_baseline=False
    if condition=='matched-SOA':paired_baseline=True
    elif condition=='fresh-independent-W':c=replace(c,reads=1,fresh_matrices=True,u_ret=0.);calls=24
    elif condition=='denser-grid':
        c=replace(c,slices=max(c.slices,4),steps=max(c.steps,5),samples_per_tooth=max(8,c.samples_per_tooth))
        if o:o=replace(o,slices=9,steps_per_slice=6)
    elif condition=='orthogonal':kind=condition
    elif condition=='life-512':c=replace(c,reads=512);calls=512
    elif condition=='life-2048':c=replace(c,reads=2048);calls=2048
    elif condition=='return-stress':
        c=replace(c,pump_lap_db=4.5,return_gdd_ps2=.035,fit_return_carrier=True)
        if o:o=replace(o,return_db=4.5,return_gdd_ps2=.12)
    elif condition=='source-stress':
        c=replace(c,slope=.008,nsp=2.29);calls=48
        if o:o=replace(o,eta_shg_Wcm2=o.eta_shg_Wcm2*.5,reference_phase_rad=.1)
    elif condition=='short-pump-life' and o:o=replace(o,reservoir_reads=96)
    elif condition!='resident':raise ValueError('Unknown holdout')
    if paired_baseline:
        r=replay(c,seed,calls,1,kind,engine=partial(SameCodeSOA,opa=o)) if o else replay(c,seed,calls,1,kind)
    elif track=='serial':r=run_chain(c,o,ch,seed,calls,1,kind)
    elif track=='raw':r=run(c,o,seed,calls,1,kind,engine=UnfilteredPump)
    else:r=run_pol(c,pol,seed,calls,1,kind)
    if 'stages' not in r:return r
    gates=gate_schedule(asdict(c))
    n=c.modes*c.teeth;rate=r['rate_gvec_s']
    for st in r['stages']:
        pulse_pj=gates['equivalent_device_ps_linear_ramps']/50.
        st['gate_pj_1V50ohm']=pulse_pj
        st['core_and_gate_fj']=(st['pj_vector']+pulse_pj)*1000/n**2
        st['headroom_mw_at_10fj']=(.01*n**2-st['pj_vector']-pulse_pj)*rate
        # Full fixed electrical SOA module replaces its included gain-generation terms.
        st['headroom_for_total_SOA_and_remaining_rails_mw']=st['headroom_mw_at_10fj']+(st.get('soa_pj',0.)+st.get('ase_pj',0.))*rate
    r['gate_pulses_per_vector']=gates['device_pulses'];return r

def main():
    a=argparse.ArgumentParser();a.add_argument('--label',required=True);a.add_argument('--batch',required=True)
    a.add_argument('--widths',type=int,nargs='+',default=[128,256]);a.add_argument('--select',nargs='+',default=[])
    a.add_argument('--conditions',nargs='+',default=['resident']);a.add_argument('--seeds',type=int,nargs='+',default=[283903,873413,596821]);args=a.parse_args()
    plan=freeze(HERE/(args.label+'-restoration.json'),args.widths)
    out=HERE/(args.label+'-'+args.batch+'-restoration.jsonl')
    done={(r['key'],r['condition'],r['heldout_seed']) for r in map(json.loads,out.open())} if out.exists() else set()
    with out.open('a',buffering=1) as fp:
        for seed in args.seeds:
            for cond in args.conditions:
                for key,case in plan['cases'].items():
                    if args.select and key not in args.select:continue
                    if (key,cond,seed) in done:continue
                    t=time.time();row=dict(key=key,condition=cond,heldout_seed=seed)
                    try:
                        with warnings.catch_warnings(),np.errstate(invalid='raise',over='raise'):
                            warnings.simplefilter('ignore',RuntimeWarning);r=evaluate(case,cond,seed)
                        json.dumps(r,allow_nan=False);row.update(result=r)
                    except (ValueError,ArithmeticError,KeyError) as ex:row.update(failed=str(ex))
                    row.update(seconds=time.time()-t,utc=datetime.now(timezone.utc).isoformat())
                    fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
