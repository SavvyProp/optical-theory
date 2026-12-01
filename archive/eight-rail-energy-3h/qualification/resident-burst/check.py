"""Observe every vector of a 96-read resident-weight block and keep per-probe errors."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import replay
original_readout = replay.tile.wave.readout_energy


class StageCheckpoint:
    """Preserve the first matrix's emitted complex fields, its ideal targets and raw meters."""

    def __init__(self,path,cfg):
        self.path=path
        self.config_hash=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()

    def save(self,fields,truth,entry,meter):
        tmp=self.path.with_suffix(".part")
        with tmp.open("wb") as stream:
            np.savez(stream,fields=np.asarray(fields),truth=truth,
                     metadata=json.dumps([self.config_hash,entry,meter],allow_nan=False))
        tmp.replace(self.path)

    def load(self):
        if not self.path.exists():
            return None
        with np.load(self.path,allow_pickle=False) as data:
            key,entry,meter=json.loads(str(data["metadata"]))
            if key!=self.config_hash:
                raise ValueError("Checkpoint configuration differs from the requested replay.")
            return data["fields"],data["truth"],entry,meter


def per_probe(samples,reads,fresh):
    result=original_readout(samples,reads,fresh)
    data=np.asarray(samples)
    result["probe_relative_rms"]=np.sqrt(data[:,0]/data[:,1]).tolist()
    result["probe_local_gain_db"]=data[:,2].tolist()
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--checkpoint",type=Path)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())
    with patch.object(replay.tile.wave,"readout_energy",per_probe):
        checkpoint=StageCheckpoint(args.checkpoint,cfg) if args.checkpoint else None
        result=replay.run(cfg,checkpoint=checkpoint)
    tmp=args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=1,allow_nan=False)+"\n")
    tmp.replace(args.out)
