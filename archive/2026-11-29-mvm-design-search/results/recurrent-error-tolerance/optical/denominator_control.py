"""Paired readouts of 128-token prefixes with protected normalizers and score mixing."""
from concurrent.futures import ProcessPoolExecutor
import json

import numpy as np

from attention_cell import (DEN_AXIS, DEN_SCALE, HERE, N, episode, loaded_read,
                            loaded_setup, metrics, physical_increment, sfg_program, summary)
from prefix_replay import run as two_stage


def recurrent(length, shaped):
    basis, compiler, encoder, response, gain = loaded_setup(length,shaped)
    rows = []
    for seed in (0,1):
        keys,cues,values = episode(seed,128)
        total = (values+DEN_SCALE*DEN_AXIS).T @ keys
        for external_z in (False, True):
            sim = compiler(np.zeros((N,N)))
            addends = values if external_z else values+DEN_SCALE*DEN_AXIS
            for key,value in zip(keys,addends):
                inc = sfg_program(np.outer(encoder@value,encoder@key),response)*gain
                sim.pumps += physical_increment(sim,inc)
            for ci,queries in enumerate((keys,cues)):
                raw = np.concatenate([loaded_read(sim,basis,queries[j:j+8],
                                            [58123,seed,128,ci,j]) for j in range(0,128,8)])
                rows.append(dict(length_mm=length,shaped=shaped,retain=1.,step=128,seed=seed,
                                 rule="attention",variant="optical_write"+("_external_z" if external_z else ""),
                                 cue_cosine=(1.,.75)[ci],peak_pump=float(abs(sim.pumps).max()),
                                 **metrics(raw,queries@total.T,values,"attention",external_z)))
    return rows


def run(case):
    if case[0]=="recurrent":
        rows = recurrent(*case[1:])
    else:
        _,length,mix,external_z = case
        rows = two_stage((length,mix,external_z,(128,)))
    print("Completed",case,flush=True)
    return rows


if __name__=="__main__":
    cases = [("recurrent",.35,False),("recurrent",.75,True),("recurrent",.75,False)]
    cases += [("two_stage",.75,mix,z) for mix in (False,True) for z in (False,True)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = sum(pool.map(run,cases),[])
    info = dict(description="All paths use the same two 128-entry prefixes from attention_cell.py and matched read noise per query. protecting_z_nrmse substitutes the true denominator of the same previously simulated numerator+denominator read. In *_external_z paths only the value is encoded optically, projection recovers the same 127 value dimensions, and the denominator from exact keys/queries is supplied externally. The latter requires storing/updating z, an extra dot and division outside this optical cost. The signed Walsh transform has fixed seed 494113, chosen once, independent of stream; RK and VR^T are compiled externally and propagate the full noisy waveform between guides. Baseline common-condition outputs are cross-checked against archived run records.",
                aggregates=summary(rows),episodes=rows)
    (HERE/'denominator_control.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
