"""Independently change both stationary matrices on every vector while the gain modules persist."""
import math
import numpy as np

def replay(build,c,seed,calls,make_w,gate_pj,charge=None):
    rng=np.random.default_rng(seed);h,F=c['banks'],c['native_lines'];n=h*F
    prior=[None,None];states=[np.full((1,h),c['gain_db']*math.log(10)/10) for _ in range(2)]
    rec=[[],[]]
    for tick in range(calls):
        truth=rng.uniform(-np.sqrt(3),np.sqrt(3),(1,n));field=None
        for j in range(2):
            W=make_w(rng,n,'dense');s=build(W,c['device_seed']+j)
            prev=prior[j]
            if prev:
                s.carry=getattr(prev,'carry',None)
                if hasattr(s,'gain_cell'):s.gain_cell=prev.gain_cell
                if hasattr(s,'hstate'):s.hstate=prev.hstate;s.rng_er=prev.rng_er
            # Only the doped device needs this load estimate for its population state.
            if hasattr(s,'trained_mw'):
                train=s.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(4,n)))
                s.flow(train,None,None,rng,True)
            if field is None:field=s.encode(truth)
            local=s.encode(s.decode(field).conj()@W.T);truth=truth@W.T;target=s.encode(truth)
            raw,unused,st=s.flow(field,None,None,rng);field,clean,states[j],rail,ase,spill=s.amplifier(raw,states[j],rng)
            den=np.vdot(target,target).real;diff=field-target
            g=20*math.log10(max(1e-16,abs(np.vdot(local,clean))/max(1e-18,np.vdot(local,local).real)))
            spent=charge(s.gain_cell,tick) if charge and hasattr(s,'gain_cell') else rail
            rec[j].append((den,np.vdot(diff,diff).real,np.sum(abs(diff[...,s.sl])**2),g,st['pump'],rail+ase,spent+ase))
            prior[j]=s
    stages=[]
    for obs in rec:
        den,full,inside,gain,pump,rail,spent=np.array(obs).T
        pj=pump.mean()+rail.mean()+gate_pj
        stages.append(dict(native_window_rms=math.sqrt(inside.sum()/den.sum()),whole_record_rms=math.sqrt(full.sum()/den.sum()),
             min_local_gain_db=gain.min(),p05_local_gain_db=np.quantile(gain,.05),direct_weight_pump_pj=pump.mean(),
             amortized_exit_rail_pj=rail.mean(),chronological_exit_rail_pj=spent.mean(),gate_pj=gate_pj,
             pj_vector=pj,with_1V_gates_fj=pj*1000/n**2,
             finite_run_with_1V_gates_fj=(pump.mean()+spent.mean()+gate_pj)*1000/n**2))
    return dict(seed=seed,actual_calls=calls,distinct_matrices_per_stage=calls,n=n,layers=stages)
