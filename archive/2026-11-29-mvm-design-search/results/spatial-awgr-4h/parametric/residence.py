"""Change the dense matrix every R vectors while preserving the same restoration pump throughout."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
from pathlib import Path
import argparse
import json
import math
import time
import numpy as np
from physical import HERE,Config,OPA,Chain,ObservedSerial,ObservedOPA,legalize,gate_schedule
from ring import native_weights

def charge(s,j):
    o=s.o;cold=j%o.reservoir_reads==0
    if hasattr(s,'ch'):
        amp=s.high0 if cold else s.feed_chain
        return (s.m//s.ch.group)*s.winenergy*amp**2/(o.pump_wall*(1-o.coupling**2))
    amp=s.r if cold else s.feed
    return s.m*s.winenergy*amp**2/(s.slope_opa*o.pump_wall*(1-o.coupling**2))

def save_summary(rows,indices):
    a=np.array([rows[i] for i in indices]);den,inside,full,pump,opa,gain,incident,returned,spill=a.T
    return dict(calls=len(a),native_window_rms=math.sqrt(inside.sum()/den.sum()),whole_record_rms=math.sqrt(full.sum()/den.sum()),
                weight_pump_pj=float(pump.mean()),restorer_pump_pj=float(opa.mean()),pj_vector=float((pump+opa).mean()),
                min_local_gain_db=float(gain.min()),p05_local_gain_db=float(np.quantile(gain,.05)),
                incident_restoration_optical_pj_per_rail_or_group=float(incident.mean()),
                actual_residual_optical_pj_per_rail_or_group=float(returned.mean()),clean_spill_power_over_reference=float(spill.sum()/den.sum()))

def main():
    a=argparse.ArgumentParser();a.add_argument('--plan',default='pilot');a.add_argument('--case',required=True);a.add_argument('--label',required=True)
    a.add_argument('--seed',type=int,default=803517);a.add_argument('--calls',type=int,default=2048)
    a.add_argument('--weight-reads',type=int,default=96);a.add_argument('--pump-reads',type=int,default=2048)
    a.add_argument('--phase-rms',type=float);a.add_argument('--grid',type=int)
    args=a.parse_args();planpath=HERE.parent/'validation'/(args.plan+'-restoration.json')
    case=json.loads(planpath.read_text())['cases'][args.case]
    c=replace(Config(**case['c']),reads=args.weight_reads,fresh_matrices=False);o=replace(OPA(**case['o']),reservoir_reads=args.pump_reads)
    if args.weight_reads==1:c=replace(c,u_ret=0.)
    if args.phase_rms is not None:o=replace(o,reference_phase_rad=args.phase_rms)
    if args.grid:c=replace(c,samples_per_tooth=args.grid,slices=4,steps=5);o=replace(o,slices=8,steps_per_slice=5)
    ch=Chain(**case['chain']) if 'chain' in case else None
    c,geo=legalize(c,o,ch);rng=np.random.default_rng(args.seed);t0=time.time()
    make=lambda s:ObservedSerial(c,s,opa=o,chain=ch) if ch else ObservedOPA(c,s,opa=o)
    stages=[make(args.seed+811*j) for j in range(2)]
    states=[np.zeros((1,c.modes)) for _ in stages];n=c.modes*c.teeth
    ret=[None,None];w=[None,None];hist=[[],[]];count=0
    resultfile=HERE/(args.label+'-residence.json')
    for j in range(args.calls):
        if j%args.weight_reads==0:
            count+=1
            for h,s in enumerate(stages):
                W=native_weights(rng,n,'dense');w[h]=W;s.program(W);ret[h]=None
                if c.model_fit!='none':raise ValueError('This holdout uses an offline direct dense compiler.')
                train=s.encode(rng.uniform(-math.sqrt(3),math.sqrt(3),(4,n)))
                _,s.pmean,_=s.flow(train,rng,training=True)
        truth=rng.uniform(-math.sqrt(3),math.sqrt(3),(1,n));field=stages[0].encode(truth)
        for h,s in enumerate(stages):
            local=s.encode(s.decode(field).conj()@w[h].T)
            truth=truth@w[h].T;ref=s.encode(truth)
            raw,r,st=s.flow(field,rng,ret[h])
            if args.weight_reads>1:ret[h]=r
            field,clean,states[h],_,_=s.amplify(raw,states[h],rng)
            norm,inside,full,spill=s.samples[-1];local=local[...,s.sl];clean=clean[...,s.sl]
            g=20*math.log10(max(1e-15,abs(np.vdot(local,clean))/np.vdot(local,local).real))
            led=s.ledger[-1]
            inc=led.get('incident_optical_pj_per_rail',led.get('incident_pj_per_group'))
            returned=led.get('all_return_optical_pj_per_rail',led.get('return_pj_per_group'))
            hist[h].append((norm,inside,full,st['pump_pj'],charge(s,j),g,inc,returned,spill))
        if (j+1)%32==0 or j+1==args.calls:
            summaries=[save_summary(r,range(j+1)) for r in hist]
            schedule=gate_schedule(asdict(c));gate=schedule['equivalent_device_ps_linear_ramps']/50
            for st in summaries:st.update(fj_mac=st['pj_vector']*1000/n**2,with_1V_gate_fj=(st['pj_vector']+gate)*1000/n**2)
            blocks=[dict(first=i+1,last=min(j+1,i+96),layers=[save_summary(s,range(i,min(i+96,j+1))) for s in hist]) for i in range(0,j+1,96)]
            audit=dict(case=args.case,source_plan=str(planpath.relative_to(HERE.parent)),seed=args.seed,config=asdict(c),opa=asdict(o),
                  chain=asdict(ch) if ch else None,layout=geo,physical_window_ps=3*stages[0].T,distinct_matrices_per_stage=count,
                  weight_residence=args.weight_reads,restorer_residence=args.pump_reads,actual_calls=j+1,requested=args.calls,layers=summaries,blocks=blocks,
                  seconds=time.time()-t0,updated_utc=datetime.now(timezone.utc).isoformat(),complete=j+1==args.calls)
            tmp=resultfile.with_suffix('.tmp');tmp.write_text(json.dumps(audit,indent=1,allow_nan=False)+'\n');tmp.replace(resultfile)
if __name__=='__main__':main()
