"""Normalized attention of a supplied prefix using two compiled optical MVMs."""
from concurrent.futures import ProcessPoolExecutor
import argparse
import json
import numpy as np
from scipy.linalg import hadamard

from attention_cell import (DEN_AXIS, DEN_SCALE, HERE, N, episode, loaded_field,
                            material_fixture, metrics, summary)


def run(setting):
    length, mix_scores, external_z, loads = setting
    _,_,basis,compiler = material_fixture(length)
    signs = np.random.default_rng(494113).choice((-1.,1.),N)
    transform = hadamard(N)*signs[None,:]/np.sqrt(N) if mix_scores else np.eye(N)
    assert np.allclose(transform.T@transform,np.eye(N))
    rows = []
    for seed in range(2):
        keys,cues,values = episode(seed,128)
        for step in loads:
            H = np.zeros((N,N))
            H[:step,:] = keys[:step]
            V = np.zeros((N,N))
            V[:,:step] = (values[:step]+DEN_SCALE*DEN_AXIS).T
            # Fixed basis change in the externally supplied masks. The second
            # matrix exactly inverts the first matrix's score basis.
            physical_V = V - np.outer(DEN_AXIS,DEN_AXIS@V) if external_z else V
            key_mask, value_mask = transform@H, physical_V@transform.T
            assert np.allclose(value_mask@key_mask,physical_V@H)
            index = dict(length_mm=length,shaped=False,retain=1.,rule="attention",step=step,
                         seed=seed,variant=("two_dfg_signed_walsh" if mix_scores else "two_dfg_prefix_replay")
                         + ("_external_z" if external_z else ""))
            try:
                read_keys, read_values = compiler(key_mask), compiler(value_mask)
            except ValueError as exc:
                rows.append(dict(**index,rejected=str(exc)))
                continue
            for ci,probes in enumerate((keys[:step],cues[:step])):
                outs = []
                middle = []
                for j in range(0,step,8):
                    qs = probes[j:j+8]
                    field = read_keys.encode(np.sqrt(N)*qs @ basis.T)
                    a = loaded_field(read_keys,field,[58123,seed,step,ci,j,0])
                    middle.append((read_keys.decode(a) @ basis).real/np.sqrt(N))
                    b = loaded_field(read_values,a,[58123,seed,step,ci,j,1])
                    outs.append((read_values.decode(b) @ basis).real/np.sqrt(N))
                scores = probes@H.T
                err = np.linalg.norm(np.concatenate(middle)-scores@transform.T)/np.linalg.norm(scores)
                rows.append(dict(**index,cue_cosine=(1.,.75)[ci],first_stage_nrmse=err,
                                 peak_key_pump=float(abs(read_keys.pumps).max()),
                                 peak_value_pump=float(abs(read_values.pumps).max()),
                                 **metrics(np.concatenate(outs),scores@V.T,values[:step],"attention",external_z)))
        print(length,seed,flush=True)
    return rows


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mix-scores",action="store_true")
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = sum(pool.map(run,[(length,args.mix_scores,False,(32,64,128)) for length in (.35,.75)]),[])
    result=dict(assumptions="Two prepared matrix banks K and augmented V at each evaluated prefix; original externally retained K,V. Raw optical field from first restored DFG passed straight to next. Fresh OPA and weight launch per read; electronic exact division after read as in recurrent benchmark. No learned nonlinearities, physical mask assembly, multi-block long-context token-count or energy estimate. Both stages use the same projected material and locked device parameters, with independent noise and no realized part-to-part spread.",
                mix_scores=args.mix_scores,aggregates=summary(rows),episodes=rows)
    output = 'prefix_replay_walsh.json' if args.mix_scores else 'prefix_replay.json'
    (HERE/output).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
