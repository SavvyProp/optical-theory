"""Optional atomic checkpoints for long, deterministic physical replays."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np


def directory(design,simulation,matrices,inputs):
    parent=os.environ.get('OPTICAL_MVM_CHECKPOINT_DIR')
    if not parent:return None
    h=hashlib.sha256()
    h.update(json.dumps([design,simulation],sort_keys=True).encode())
    for a in (matrices,inputs):h.update(np.ascontiguousarray(a).view(np.uint8))
    folder=Path(__file__).resolve().parent
    # The same numerical inputs under a different optical solver need a new cache.
    for name in ('system_run','complex_mvm','finite_complex','sideband','routing_complex','shared_output','transport','pump_pair','pulse'):
        h.update((folder/f'{name}.py').read_bytes())
    path=Path(parent)/h.hexdigest()[:24]
    path.mkdir(parents=True,exist_ok=True)
    return path


def save(path,**arrays):
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as f:np.savez(f,**arrays)
    temporary.replace(path)
