"""Bound the dispersive inverse's pump norm and measure the actual delivered exterior fields."""
import argparse
import inspect
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
from scipy.linalg import solve

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent.parent))
import replay


def fit_dispersive(mat, target, inside, ridge, exterior_weight, audit):
    """Least squares with separate native/exterior field weights and a pump-norm penalty."""
    # Native rows have field weight one. The exterior contribution uses the
    # unfiltered physical field with its adjustable weight, not an ideal stopband.
    weights=np.where(inside,1.,exterior_weight)
    weighted=weights[:,None]*mat
    gram=weighted.conj().T@weighted
    norm_scale=np.trace(gram).real/gram.shape[0]
    gram.flat[::gram.shape[0]+1]+=ridge**2*norm_scale
    pump=solve(gram,weighted.conj().T@(weights*target),assume_a="pos",check_finite=False)
    actual=mat@pump
    delta=actual-target
    for name, v in (("target_native",target[inside]),("native_residual",delta[inside]),
                    ("exterior_residual",delta[~inside]),("exterior_actual",actual[~inside])):
        audit[name]+=float(np.vdot(v,v).real)
    return pump


def compiler(ridge, exterior_weight, filter_weight=False):
    """Reuse the actual calibrated material-aperture and finite-waveform fit."""
    import stationary
    if ridge<=0 or not 0<exterior_weight<=1:
        raise ValueError("The ridge must be positive and the exterior field weight must be in (0,1].")
    source=inspect.getsource(stationary.compile_stationary)
    changes=(
        ("np.sinc(.001*c['pitch']*((z[None,:]-mid)*c['walk_ps']+(rr-mid)*(c['walk_ps']-c['idler_walk_ps'])))",
         "pair_transfer(op,z[None,:],rr)"),
        ("power=0.\n", "power=0.\n    op.dispersive_audit=dict(target_native=0.,native_residual=0.,exterior_residual=0.,exterior_actual=0.)\n"),
        ("physical[k]=inverse(B,A@physical[k])",
         "physical[k]=fit_dispersive(B,A@physical[k],valid[iq],ridge,exterior(op,r[iq]),op.dispersive_audit)"),
        ("if cond>1e5:raise ValueError('Stationary dispersive map is ill-conditioned.')",
         "# A regularized fit can tolerate a singular unregularized map."),
    )
    for original,replacement in changes:
        if source.count(original)!=1:
            raise RuntimeError(f"Archived stationary program changed at {original!r}.")
        source=source.replace(original,replacement)
    def exterior(op, rows):
        if filter_weight:
            transfer=op.out_h[(rows*op.span)%op.ns]
            return np.maximum(exterior_weight,np.abs(transfer))
        return exterior_weight
    scope=dict(vars(stationary),pair_transfer=replay.pair_transfer,fit_dispersive=fit_dispersive,
               ridge=ridge,exterior=exterior)
    exec(compile(source,"bounded native dispersion inverse","exec"),scope)
    return scope["compile_stationary"]


def exterior_fractions(field, word, native):
    """Orthogonal split on the physical output record, including all vacuum and leakage."""
    packet=field[...,word]
    bins=np.fft.fft(packet,axis=-1,norm="ortho")
    in_window=float(np.vdot(packet,packet).real)
    total=float(np.vdot(field,field).real)
    keep=bins[...,native]
    in_band=float(np.vdot(keep,keep).real)
    return dict(record_power=total, native_in_word_power=in_band,
                outside_native_in_word_power=max(0.,in_window-in_band),
                outside_word_power=max(0.,total-in_window))


def run(config,ridge,exterior_weight,filter_weight=False):
    class MeasuredArray(replay.Array):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            self.rec["spectral_partition"]={"before_row":[],"delivered":[]}
            self.rec["native_signed_fit"]=getattr(self,"dispersive_audit",None)
        def amplifier(self,raw,state,rng):
            result=super().amplifier(raw,state,rng)
            for port,field in (("before_row",raw),("delivered",result[0])):
                self.rec["spectral_partition"][port].append(exterior_fractions(field,self.sl,self.grid))
            return result

    default=replay.material_compiler
    build=(lambda: compiler(ridge,exterior_weight,filter_weight)) if ridge else default
    with patch.object(replay,"Array",MeasuredArray),patch.object(replay,"material_compiler",build):
        doc=replay.run(config)
    return doc


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--ridge",type=float,default=.03)
    ap.add_argument("--exterior-weight",type=float,default=.2)
    ap.add_argument("--filter-weight",action="store_true",help="Use the measured-model output filter magnitude on exterior teeth, with the chosen field weight as a floor.")
    a=ap.parse_args()
    config=json.loads(a.config.read_text())
    filter_weight=bool(config.pop("weight_by_output_filter",False) or a.filter_weight)
    start=time.monotonic()
    try:
        output=run(config,a.ridge,a.exterior_weight,filter_weight)
    except (ValueError,ArithmeticError,np.linalg.LinAlgError) as err:
        output=dict(status="rejected",settings=config,rejected=str(err))
    output.update(compiler_ridge=a.ridge,compiler_exterior_field_weight=a.exterior_weight,weight_by_output_filter=filter_weight,
                  elapsed_seconds=time.monotonic()-start)
    tmp=a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(output,indent=1,allow_nan=False)+"\n")
    tmp.replace(a.out)
    print(a.out.name,output["status"],output.get("rejected",""),flush=True)
