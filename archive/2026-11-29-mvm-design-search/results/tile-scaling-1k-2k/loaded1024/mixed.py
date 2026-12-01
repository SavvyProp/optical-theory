"""Native unequal-width rails. Both dense stages propagate the complete three-period optical field."""

from dataclasses import replace
from types import SimpleNamespace
import math
import numpy as np
from scipy.linalg import block_diag
from stationary_edge import RestoredBank, native_basis, pair_code, make_w, audit, charge


def measure_mixed(c,geo,o,widths,edge,seed,calls,*,fresh=False,weight_life=96,fit=0,probe='random',engine=RestoredBank,chain=None):
    if probe != 'random' or fit:
        raise ValueError("Unequal-rail replay currently uses directly compiled dense matrices.")
    width=sum(widths)
    h,F=c['banks'],c['native_lines']
    if h!=len(widths):
        raise ValueError("Mismatch between the physical rails and port code.")
    c=dict(c,reads=1 if fresh else weight_life,u_ret=0. if fresh else c['u_ret'])
    definition=SimpleNamespace(k=F,hermitian=True,T=1000/c['pitch'],logical_to_teeth=pair_code(F,o.pair_phase))
    basis,proof=native_basis(definition,max(widths),edge,c.get('native_rotation'))
    conversion=block_diag(*(basis[:,:w] for w in widths))
    o=replace(o,fit_depletion=o.fit_depletion*width/(h*F))
    layout=audit(geo,o,chain)
    if not layout['positive_synchronous_pump_storage']:
        raise ValueError("Output pump cannot return in time.")
    gate=(geo['sum_gate_on_ps_per_vector']+2*c.get('restorer_read_margin_ps',0.)*h)/50
    pilot=np.random.default_rng(seed+35597)
    weights=np.random.default_rng(seed+14333)
    vectors=pilot.uniform(-np.sqrt(3),np.sqrt(3),(calls,width))
    target=vectors.copy()
    input_field=None
    stages=[]
    for stage in range(2):
        rng=np.random.default_rng(seed+9833+stage*39419)
        energies=[];errs=[];gains=[]
        obj=None
        next_fields=[]
        for t in range(calls):
            if fresh or t==0 or t%weight_life==0:
                W=make_w(weights,width,'dense')
                physical=conversion@W@conversion.T
                prev_gain=None if obj is None else obj.gain_cell
                prev_carry=None if obj is None else obj.carry
                del obj
                obj=engine(c,physical,seed+857*stage,o=o,ch=chain)
                if prev_gain is not None:
                    obj.gain_cell=prev_gain;obj.carry=prev_carry
                training=obj.encode(pilot.uniform(-np.sqrt(3),np.sqrt(3),(4,width))@conversion.T)
                _,mu,_=obj.flow(training,None,None,rng,True)
                obj.lock_external_return(mu)
                returned=None
            x=target[t:t+1]
            field=obj.encode(x@conversion.T) if stage==0 else input_field[t]
            ideal=obj.encode((x@W.T)@conversion.T)
            local=obj.encode(((obj.decode(field)@conversion).conj()@W.T)@conversion.T)
            raw,returned,ledger=obj.flow(field,returned,mu,rng)
            if fresh: returned=None
            out,clean,_,epump,ase,_=obj.amplifier(raw,None,rng)
            gains.append(20*math.log10(max(1e-15,abs(np.vdot(local,clean))/max(1e-20,np.vdot(local,local).real))))
            delta=out-ideal;errors=[np.vdot(ideal,ideal).real,np.vdot(delta,delta).real,
                                     np.linalg.norm(delta[...,obj.sl])**2]
            errs.append(errors)
            energies.append((ledger['pump'],epump+ase,charge(obj.gain_cell,t)+ase))
            next_fields.append(out)
            target[t]=x@W.T
        u=np.arange(calls)%weight_life==0
        weight,restore,chron=np.array(energies).T
        w=weight.mean() if fresh else (weight[u].mean()+(weight_life-1)*weight[~u].mean())/weight_life
        den,full,inside=np.array(errs).sum(axis=0)
        total=w+restore.mean()+gate
        stages.append(dict(whole_record_rms=float(np.sqrt(full/den)),native_window_rms=float(np.sqrt(inside/den)),min_local_gain_db=float(min(gains)),
                           p05_local_gain_db=float(np.quantile(gains,.05)),weight_pump_pj=float(w),restoration_pj=float(restore.mean()),gate_pj=float(gate),total_pj_vector=float(total),
                           with_1V_gates_fj=float(total*1000/width**2),chronological_restoring_pj=float(chron.mean()),
                           finite_run_with_1V_gates_fj=float((weight.mean()+chron.mean()+gate)*1000/width**2)))
        input_field=next_fields
        del obj,mu,returned
    return dict(n=width,calls=calls,device_seed=seed,distinct_matrices_per_stage=calls if fresh else math.ceil(calls/weight_life),
                logical_coordinates_per_rail=widths,config=c,opa=o.__dict__,chain=chain.__dict__ if chain else None,native_basis=proof,layers=stages,
                physical_signal_teeth_per_mode=F,physical_DFG_sites=geo['physical_guides'],restorer_sites=h,
                actual_TOPS=2*width**2/geo['issue_ps'],rate_gvec_s=1000/geo['issue_ps'],occupied_optical_mm2=layout['occupied_optical_mm2'],
                physical_base_geometry=geo,layout=layout)
