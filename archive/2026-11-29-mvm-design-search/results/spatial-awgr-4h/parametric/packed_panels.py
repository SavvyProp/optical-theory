"""Compare fully pumped, independent-complex outputs on a fixed retuned 256-real dense MVM."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import argparse
import json
import time
import numpy as np
from packed import HERE,Config,Front,OPA,Chain,Shutter,measure
from hybrid_gain import Hybrid
from gain_equalizer import Equalizer

def freeze(file):
    if file.exists():return json.loads(file.read_text())['cases']
    source=HERE.parent/'modes/quadrature-retuned.jsonl'
    wanted=[2,64,4,'serpentine',False,60000,23,1,1,.95,30]
    a=next(r for r in map(json.loads,source.open()) if r.get('parameters')==wanted)
    c=replace(Config(**a['config']),samples_per_tooth=6,slices=3,walk_ps=.15,steps=3,fit_samples=12,fit_target_db=.31)
    f=replace(Front(**a['front']),front_nslices=3,front_walk_ps=.15)
    cases={}
    for key,form,trim,guard in [('mirror-filtered','mirror',.30,False),('mirror-wide','wide',.30,True),
                  ('two-arm','dual',.12,True),('two-arm-series','serial',.23,True),
                  ('two-arm-high','dual',.39,True),('two-arm-series-high','serial',.45,True)]:
        o=OPA(length_mm=16.5,signal_gap_bins=10,reference_phase_rad=.025,return_gdd_ps2=.025,pump_excess_db=trim,
              prefilter_kind='wide' if form=='wide' else ('native' if form=='mirror' else 'none'),slices=5,steps_per_slice=4)
        ch=Chain(group=2,length_ratio=1.16) if form=='serial' else None
        hy=Hybrid(one_pump_in_series=form=='serial') if form in ('dual','serial') else None
        sh=Shutter(edge_ps=3.,pad_ps=2.5,insert_db=.5,length_mm=2.8) if guard else None
        cases[key]=dict(c=asdict(c),f=asdict(f),o=asdict(o),ch=asdict(ch) if ch else None,hy=asdict(hy) if hy else None,sh=asdict(sh) if sh else None)
    file.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),reference=source.name,reference_parameters=wanted,cases=cases),indent=1)+'\n')
    return cases

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--name',default='fixed');ap.add_argument('--out',default='pilot');ap.add_argument('--cases',nargs='*')
    ap.add_argument('--conditions',nargs='+',default=['96','fresh']);ap.add_argument('--seeds',nargs='+',type=int,default=[503771,816293])
    ap.add_argument('--calls',type=int,default=96);ap.add_argument('--egress-fit',action='store_true');a=ap.parse_args()
    cases=freeze(HERE/(a.name+'-packed-settings.json'));out=HERE/(a.name+'-'+a.out+'-packed.jsonl')
    done={tuple(x['id']) for x in map(json.loads,out.open())} if out.exists() else set()
    for seed in a.seeds:
        for mode in a.conditions:
            for key,p in cases.items():
                if (a.cases and key not in a.cases) or (key,mode,seed) in done:continue
                c=Config(**p['c']);f=Front(**p['f']);o=OPA(**p['o']);ch=Chain(**p['ch']) if p['ch'] else None
                hy=Hybrid(**p['hy']) if p['hy'] else None;sh=Shutter(**p['sh']) if p['sh'] else None
                if mode=='archive':c=replace(c,slope=.008)
                if mode=='source-stress':c=replace(c,slope=.008,nsp=2.29);o=replace(o,eta_shg_Wcm2=o.eta_shg_Wcm2*.5,reference_phase_rad=.10)
                if mode=='4p5dB':c=replace(c,pump_lap_db=4.5);o=replace(o,return_db=4.5);f=replace(f,front_pump_lap_db=4.5)
                if mode=='frozen-chip-fit':f=replace(f,weight_fit_reuse=True)
                if mode=='direct':c=replace(c,model_fit='none')
                calls=min(a.calls,16) if mode=='fresh' else a.calls;row=dict(id=[key,mode,seed]);t=time.time()
                try:
                    eq=Equalizer(ridge=.06,frequency_radius=4) if a.egress_fit else None
                    with np.errstate(over='raise',invalid='raise'):r=measure(c,f,o,ch,sh,seed,calls,fresh=mode=='fresh',hybrid=hy,calibration_warmup=5,equalizer=eq)
                    json.dumps(r,allow_nan=False);row['result']=r
                except (ValueError,ArithmeticError,KeyError) as ex:row['failed']=str(ex)
                row.update(seconds=time.time()-t,utc=datetime.now(timezone.utc).isoformat())
                with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
