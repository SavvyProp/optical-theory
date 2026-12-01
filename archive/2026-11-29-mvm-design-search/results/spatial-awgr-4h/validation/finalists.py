"""Freeze training-only selections and compare them on new optical devices and dense matrices."""
import argparse
from dataclasses import replace
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def data(track):
    path={'travel':'parametric/physical-trials.jsonl','aperture':'parametric/gated-trials.jsonl',
          'stationary':'parametric/stationary-trials.jsonl','carrier':'carrier-gain/trials.jsonl',
          'doped':'erbium/compensated.jsonl','shared':'carrier-gain/replica-trials.jsonl'}[track]
    for line in (ROOT/path).open():
        a=json.loads(line)
        if 'score' not in a or a['phase'] not in ('fit','search'):continue
        r=a.get('result',a);c=r['config'];n=r.get('n',0) or c['modes']*c['teeth']
        if track in ('travel','aperture'):
            area=r['physical_layout']['combined_occupied_optical_mm2'];st=r['stages'];ek='core_and_1V_gates_fj';er='entire_3T_rms'
            setting={k:r.get(k) for k in ['config','opa','chain','shutter']};setting['chain']=setting['chain'] or r.get('pump_chain') or a.get('ch')
        elif track=='stationary':
            area=r['restoration_layout']['occupied_optical_mm2'];st=r['layers'];ek='including_1V_gates_fj';er='full_rms'
            setting={k:r.get(k) for k in ['config','opa','chain','base_geometry']}
        elif track=='carrier':
            area=r['site_delay_facet_mm2'];st=r['stages'];ek='with_gates_fj';er='full_rms'
            setting={k:r[k] for k in ['config','carrier']}
        elif track=='doped':
            area=r['total_occupied_pic_mm2'];st=r['layers'];ek='including_1V_gates_fj';er='full_rms'
            setting={k:r[k] for k in ['config','erbium','base_layout']}
        else:
            area=r['occupied_optical_mm2'];st=r['layers'];ek='including_bias_and_1V_gates_fj';er='aggregate_with_offslot_bound_rms'
            setting={k:r[k] for k in ['config','carrier','selector','base_layout']}
        e=max(s[ek] for s in st);one,two=[s[er] for s in st];g=min(s['min_local_gain_db'] for s in st)
        score=e+200*max(0.,one-.10)+145*max(0.,two-.15)+5*max(0.,-.1-g)+.04*max(0.,area-50)+.1*max(0.,area-100)
        if track in ('carrier','shared'):score+=.01*max(0.,st[0].get('peak_junction_current_mA',st[0].get('peak_junction_mA',0.))-250)
        yield dict(track=track,source=path,index=a['i'],group=a.get('group',a.get('key')),width=n,area_screen_mm2=area,
                   training_energy=e,training_rms=[one,two],training_min_gain=g,training_score=score,setting=setting)

def select(track,rows):
    filters={'main-N128':lambda a:a['width']==128, 'largest-N':lambda a:a['width']>=192}
    if track=='travel':filters['coupled-restoration-pump']=lambda a:a['width']==128 and 'serial' in a['group']
    if track=='aperture':filters['slower-switch']=lambda a:a['width']==128 and 'fast' not in a['group']
    if track=='stationary':filters['ordinary-real-comb']=lambda a:a['width']==128 and 'phase-preserving' in a['group']
    if track=='carrier':filters['practical-drive']=lambda a:a['width']==128 and 'practical' in a['group']
    if track=='shared':
        filters['multiple-copies']=lambda a:a['setting']['selector']['copies']>1 and a['width']==128
    out={}
    for k,fn in filters.items():
        candidates=[a for a in rows if fn(a)]
        if candidates:out[k]=min(candidates,key=lambda a:a['training_score'])
    return out

def evaluate(case,seed,cond):
    track=case['track'];s=case['setting'];calls=96 if cond!='fresh' else 16
    def path(sub):sys.path.insert(0,str(ROOT/sub))
    if track in ('travel','aperture'):
        path('parametric')
        from physical import physical_replay,OPA,Config,Chain
        from gated import Shutter
        c=Config(**s['config']);o=OPA(**s['opa']);ch=Chain(**s['chain']) if s['chain'] else None
        if 'serial' in case['group'] and not ch:raise ValueError('Missing serial pump route')
        sh=Shutter(**s['shutter']) if s['shutter'] else None
        if cond=='fresh':c=replace(c,reads=1,fresh_matrices=True,u_ret=0.)
        if cond=='archive':c=replace(c,slope=.008)
        if cond=='return':
            c=replace(c,pump_lap_db=4.5,return_gdd_ps2=.035);o=replace(o,return_db=4.5,return_gdd_ps2=.12)
        if cond=='grid':
            c=replace(c,slices=max(c.slices,4),steps=5,samples_per_tooth=8);o=replace(o,slices=8,steps_per_slice=5)
        return physical_replay(c,o,ch,seed,calls,shutter=sh)
    if track=='carrier':
        path('carrier-gain')
        from rail import run,Config,Carrier
        c=Config(**s['config']);q=Carrier(**s['carrier'])
        if cond=='fresh':c=replace(c,reads=1,fresh_matrices=True,u_ret=0.)
        if cond=='archive':c=replace(c,slope=.008)
        if cond=='device':q=replace(q,eta=.55,transparency_mw=18.,ase_equiv_thz=4.,henry=2.5)
        return run(c,q,seed,calls)
    c=s['config'].copy();c['device_seed']=340759+seed%13013
    if cond=='archive':c['slope']=.008
    if cond=='return':c.update(return_db=4.5,external_return_gdd_ps2=.035,lock_return_phase=True)
    if cond=='fresh':c.update(reads=1,u_ret=0.)
    if track=='shared':
        path('carrier-gain')
        from replicas import Carrier,Selector,measure
        q=Carrier(**s['carrier']);sel=Selector(**s['selector'])
        return measure(c,s['base_layout'],q,sel,seed,calls,fresh=cond=='fresh')
    from fresh_banks import replay as independently_changed
    if track=='stationary':
        path('parametric')
        from stationary_opa import physical,RestoredBank,OPA,Chain
        from residence import charge
        from banked_star import make_w
        o=OPA(**s['opa']);ch=Chain(**s['chain']) if s['chain'] else None;geo=s['base_geometry']
        if cond=='return':o=replace(o,return_db=4.5,return_gdd_ps2=.12)
        if cond=='fresh':
            gate=(geo['sum_gate_on_ps_per_vector']+2*c.get('restorer_read_margin_ps',0.)*c['banks'])/50
            return independently_changed(lambda W,d:RestoredBank(c,W,d,o=o,ch=ch),c,seed,calls,make_w,gate,charge)
        return physical(c,geo,o,ch,seed,calls)
    path('erbium')
    from edf import Er,run,DopedBank
    from banked_star import make_w
    q=Er(**s['erbium']);geo=s['base_layout']
    if cond=='fresh':
        gate=(geo['sum_gate_on_ps_per_vector']+2*c.get('erbium_shutter_margin_ps',1.)*c['banks'])/50
        return independently_changed(lambda W,d:DopedBank(c,W,d,er=q),c,seed,calls,make_w,gate)
    return run(c,geo,q,seed,calls)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--track',required=True);ap.add_argument('--name',default='midpoint')
    ap.add_argument('--seeds',type=int,nargs='+',default=[673199,792211]);ap.add_argument('--conditions',nargs='+',default=['resident','fresh'])
    ap.add_argument('--cases',nargs='*');a=ap.parse_args()
    stamp=HERE/(a.name+'-'+a.track+'-settings.json')
    if not stamp.exists():
        cases=select(a.track,list(data(a.track)))
        if not cases:raise ValueError('No completed training candidates for this track')
        stamp.write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),cases=cases),indent=1,allow_nan=False)+'\n')
    cases=json.loads(stamp.read_text())['cases'];out=HERE/(a.name+'-'+a.track+'-heldout.jsonl')
    done={tuple(d['id']) for d in map(json.loads,out.open())} if out.exists() else set()
    for seed in a.seeds:
        for cond in a.conditions:
            for k,c in cases.items():
                if a.cases and k not in a.cases:continue
                key=(k,cond,seed)
                if key in done:continue
                t=time.time();row=dict(id=key,case_source_index=c['index'])
                try:
                    with np.errstate(over='raise',invalid='raise'):r=evaluate(c,seed,cond)
                    json.dumps(r,allow_nan=False);row['result']=r
                except (ValueError,ArithmeticError,KeyError) as exc:row['failed']=str(exc)
                row.update(seconds=time.time()-t,utc=datetime.now(timezone.utc).isoformat())
                with out.open('a') as fp:fp.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
