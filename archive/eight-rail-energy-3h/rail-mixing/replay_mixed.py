"""Test a passive eight-rail change of basis before/after saturated gain stages."""
import argparse
import inspect
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy.linalg import hadamard

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import replay

H = hadamard(8).astype(float) / np.sqrt(8)


def mix_field(matrix, field):
    return np.einsum("ab,vbt->vat",matrix,field,optimize=True)


def mix_weights(weights):
    inputs = weights.shape[0] // 8
    blocks = weights.reshape(8,inputs,8,inputs)
    return np.einsum("ar,rscj,bc->asbj",H,blocks,H,optimize=True).reshape(weights.shape)


def run(cfg, loss_db, internal_focus):
    if loss_db < 0:
        raise ValueError("Mixer insertion must be nonnegative")
    amplitude = 10**(-loss_db/20)
    vacuum_factor = np.sqrt(1-amplitude**2)

    class MixedArray(replay.Array):
        def __init__(self,config,weights,seed,**kwargs):
            super().__init__(config,mix_weights(weights)/amplitude**2,seed,**kwargs)
            self.mixer_rng = np.random.default_rng(seed+91821)

        def flow(self,x,ret,mean,rng,training=False):
            external_pj = float(np.sum(abs(x)**2)*self.bright*replay.HPJ/self.FS)
            incoming = amplitude*mix_field(H,x)
            # The stage-one external coherent state is seeded by the base model.
            # The second mixer receives stage one's actual noisy waveform.
            if self.stage>1 and not training:
                incoming += vacuum_factor*replay.half_vacuum(self.mixer_rng,x.shape,self.FS,self.bright)
            result=super().flow(incoming,ret,mean,rng,training)
            if not training:
                self.rec["signal_optical_pj"][-1]=external_pj
            return result

        def amplifier(self,raw,state,rng):
            y,clean,rec,cost,ase,spill=super().amplifier(raw,state,rng)
            outgoing=amplitude*mix_field(H.T,y)
            outgoing+=vacuum_factor*replay.half_vacuum(self.mixer_rng,y.shape,self.FS,self.bright)
            return outgoing,amplitude*mix_field(H.T,clean),rec,cost,ase,spill

    runner=replay.tile.wave.run
    if internal_focus:
        if cfg["challenge"]!="focus":
            raise ValueError("Internal-focus test requires the focused Householder challenge")
        original=inspect.getsource(runner)
        marker="eigen=[initial,hard,initial]"
        if original.count(marker)!=1:
            raise RuntimeError("Archived Householder generator changed")
        source=original.replace(marker,"hard=(H.T@hard.reshape(8,-1)).ravel(); "+marker)
        namespace={}
        # Keep the runtime simulator lookups (in particular RestoredBank) dynamic.
        with patch.dict(runner.__globals__,{"H":H}):
            exec(compile(source,"Householder mapping into a single internal rail","exec"),runner.__globals__,namespace)
            with patch.object(replay,"Array",MixedArray),patch.object(replay.tile.wave,"run",namespace["run"]):
                result=replay.run(cfg)
    else:
        with patch.object(replay,"Array",MixedArray):
            result=replay.run(cfg)
    result["port_mixers"]=dict(matrix="normalized 8 x 8 Walsh-Hadamard on the spatial index",
                               insertion_db_per_mixer=loss_db, mixers=2, couplers_per_mixer=12,
                               internal_focus=internal_focus, uniform_flat_response=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--loss-db",type=float,default=.30)
    parser.add_argument("--internal-focus",action="store_true")
    a=parser.parse_args()
    cfg=json.loads(a.config.read_text())
    try:
        result=run(cfg,a.loss_db,a.internal_focus)
    except (ArithmeticError,ValueError,np.linalg.LinAlgError) as error:
        result={"status":"rejected","rejected":str(error),"config":cfg}
    a.out.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
