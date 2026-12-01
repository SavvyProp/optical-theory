"""Inspect one actual tile's calibrated native/exterior equation conditioning before waveform fitting."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from regularized import HERE, fit_dispersive, replay
from stationary import StaticBlock


class Captured(Exception):
    pass


def inspect_case(base,s,p):
    config=dict(base,passive_signal_beta2_ps2_km=s,passive_partial_beta2_ps2_km=p,
                calibrated_passive_signal_beta2_ps2_km=s,calibrated_passive_partial_beta2_ps2_km=p)
    result={}
    def capture(op,w):
        # StaticBlock's gate-fit cache is unnecessary for this cold linear
        # matrix diagnostic. The full propagation study retains that gate fit.
        bo,bi=3,5
        with patch.dict(op.c,fit_steps=0): block=StaticBlock(op,bi,bo)
        f=op.f;z=op.grid;u=op.pump_u
        sub_w=np.asarray(w[bo*f:(bo+1)*f,bi*f:(bi+1)*f])
        sg=np.exp(1j*op.return_curvature(z,True)[block.site].T*block.visit)
        cases={};summaries=[]
        for k in u:
            r=k-z;inside=(r>=0)&(r<f)
            if not np.any(inside): continue
            B=block.A*sg*np.exp(-1j*op.return_curvature(r,False)[block.site].T*block.remaining)
            full=np.linalg.svd(B,compute_uv=False)
            valid=np.linalg.svd(B[inside],compute_uv=False)
            summaries.append((int(k),int(sum(inside)),float(full[0]/full[-1]),float(valid[0]/valid[-1])))
            target=np.zeros(f,dtype=complex)
            target[inside]=(sub_w[r[inside],z[inside]]*op.chirp[r[inside]]*op.chirp[z[inside]]/
                            (replay.pair_transfer(op,z[inside],r[inside])*op.out_native_h[r[inside]]))
            for name,ridge,weight in (("exact",0.,1.),("ridge_0p01_ext_0p1",.01,.1),
                                      ("ridge_0p03_ext_0p2",.03,.2),("ridge_0p03_ext_1",.03,1.),
                                      ("ridge_0p08_ext_0p2",.08,.2)):
                if name not in cases:
                    cases[name]=dict(pump_norm2=0.,target_power=0.,native_error=0.,exterior_result=0.)
                if ridge:
                    scratch=dict(target_native=0.,native_residual=0.,exterior_residual=0.,exterior_actual=0.)
                    pump=fit_dispersive(B,target,inside,ridge,weight,scratch)
                else: pump=np.linalg.solve(B,target)
                got=B@pump;delta=got-target
                resultvec=(pump,target,delta[inside],got[~inside])
                for nm,v in zip(cases[name],resultvec): cases[name][nm]+=float(np.vdot(v,v).real)
        exact=cases["exact"]["pump_norm2"]
        for a in cases.values():
            a["pump_energy_relative_to_exact"]=a["pump_norm2"]/exact
            a["relative_native_field_rms"]=float(np.sqrt(a["native_error"]/a["target_power"]))
            a["relative_exterior_field_rms"]=float(np.sqrt(a["exterior_result"]/a["target_power"]))
        worst=max(summaries,key=lambda a:a[2]);win=max(summaries,key=lambda a:a[3])
        result.update(signal=s,partial=p,tile=[bo,bi],full_condition_max=worst[2],full_worst_pump_index=worst[0],
                      count_native_equations_at_worst=worst[1],native_only_condition_at_worst=worst[3],
                      native_only_condition_max=win[3],native_only_worst_pump_index=win[0],fits=cases)
        raise Captured
    try:
        with patch.object(replay,"material_compiler",lambda: capture): replay.run(config)
    except Captured: return result
    raise RuntimeError("The actual matrix compiler was never called.")


if __name__=="__main__":
    base=json.loads((HERE/"narrow_s+10_p+10_known.config.json").read_text())
    rows=[]
    for s,p in ((0,0),(10,10),(-10,-10),(50,50),(50,-50),(150,150),(300,300)):
        sample=inspect_case(base,s,p);rows.append(sample)
        tmp=HERE/"condition.tmp"
        tmp.write_text(json.dumps(rows,indent=1,allow_nan=False)+"\n")
        tmp.replace(HERE/"condition.json")
        print(s,p,sample["full_condition_max"],sample["native_only_condition_max"],flush=True)
