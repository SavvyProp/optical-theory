"""Projected 1024 x 1024 associative update with 64 independently written blocks.

The same per-pair SFG × DFG response applies in each local 128×128 block.
A separable floating-point factorization of only that device response accelerates
updates of the full dense logical state; neither the state nor learned W is
factorized. Run with OPENBLAS_NUM_THREADS=1.
"""
from pathlib import Path
import json

import numpy as np
from scipy.linalg.blas import dger

from recall import normalize, score
from type_ii import pair_aperture
from write_model import SFGWriter, native_encoder

HERE = Path(__file__).resolve().parent
WIDTH, RAILS, N = 1024, 8, 128
LOADS = (128, 256, 512, 1024, 2048)


def filters(writer):
    u = native_encoder()
    left, gain, right = np.linalg.svd(writer.transfer, full_matrices=False)
    useful = gain > 1e-12*gain[0]
    pairs = []
    for a, sv, b in zip(left[:,useful].T, gain[useful], right[useful]):
        # ΔW = Re[(U†diag(a)U)g ((U†diag(b)U)x)^T] * sv.
        lhs = u.conj().T @ (a[:, None]*u)
        rhs = u.conj().T @ (b[:, None]*u)
        for l, r in [(lhs.real, rhs.real), (lhs.imag, -rhs.imag)]:
            if np.linalg.norm(l)*np.linalg.norm(r)*sv > gain[0]*1e-12:
                pairs.append((np.ascontiguousarray(l.T*sv), np.ascontiguousarray(r.T)))
    return pairs


def write(state, key, err, factors):
    if factors is None:
        dger(1., err, key, a=state, overwrite_a=1)
    else:
        for l,r in factors:
            g = np.ravel(err.reshape(RAILS,N)@l)
            x = np.ravel(key.reshape(RAILS,N)@r)
            dger(1.,g,x,a=state,overwrite_a=1)


def native_check(writer, factors):
    rng = np.random.default_rng(15862)
    g,x = rng.normal(size=(2,WIDTH))
    state = np.zeros((WIDTH,WIDTH),order="F")
    write(state,x,g,factors)
    blocks = [[writer.delta(gi,xj) for xj in x.reshape(RAILS,N)] for gi in g.reshape(RAILS,N)]
    expected = np.block(blocks)
    relative = np.linalg.norm(state-expected)/np.linalg.norm(expected)
    assert relative < 1e-10
    return float(relative)


def stream(seed, factors):
    rng = np.random.default_rng([44521,seed])
    keys = normalize(rng.normal(size=(max(LOADS),WIDTH)))
    values = normalize(rng.normal(size=keys.shape))
    nuisance = rng.normal(size=keys.shape)
    nuisance -= np.sum(nuisance*keys,axis=1,keepdims=True)*keys
    cues = .7*keys+np.sqrt(1-.7**2)*normalize(nuisance)
    rows=[]
    for design,params in [("digital",None),("type_ii_035",factors)]:
        state = np.zeros((WIDTH,WIDTH),order="F")
        for i,(key,value) in enumerate(zip(keys,values),1):
            error = value-state@key
            write(state,key,error,params)
            if i not in LOADS:
                continue
            for cosine,queries in [(1.,keys[:i]),(.7,cues[:i])]:
                result = queries @ state.T
                metrics = score(result,values[:i],values[:i],np.arange(i))
                rows.append(dict(design=design,writes=i,cue_cosine=cosine,seed=seed,
                                 **{k:float(v) for k,v in metrics.items()}))
        print("completed",seed,design,flush=True)
    return rows


if __name__=="__main__":
    writer=SFGWriter("scalar",fields=(pair_aperture(.35), np.zeros((2,132))))
    factors=filters(writer)
    check=native_check(writer,factors)
    seeds=[103,117,239]
    data=[]
    for seed in seeds:
        data.extend(stream(seed,factors))
    pooled=[]
    for size in LOADS:
        for design in ("digital","type_ii_035"):
            for cue in (1.,.7):
                selected=[r for r in data if (r["design"],r["writes"],r["cue_cosine"])==(design,size,cue)]
                pooled.append(dict(writes=size,design=design,cue_cosine=cue,
                                   **{k:float(np.mean([r[k] for r in selected]))
                                      for k in ("top1","value_nrmse","cosine","old_quarter_top1","new_quarter_top1")}))
    result=dict(width=WIDTH,rails=RAILS,independent_blocks=64,logical_block_size=N,
                physical_teeth_per_rail=132,learning_rate=1.,seeds=seeds,updates_per_seed=max(LOADS),
                model="0.35 mm weak uniform type-II response on each DFG×SFG block, common fixed gain per parity and correct temporal registration. All blocks accumulate independently; ideal coherent output sum, compensated return dispersion, perfect field retention, no read/write noise or loading, no absolute gain or power test. Keys and values are independent random unit vectors over all 1024 coordinates. Each optic/digital update uses its own pre-write residual. Top-1 scores compare every stored key/cue with every dictionary value in that episode.",
                device_response_real_separable_terms=len(factors),full_64_block_reference_rms=check,
                scores=pooled,episodes=data)
    HERE.joinpath("full_array_recall.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    for row in pooled:
        if row["cue_cosine"]==.7:
            print(row["writes"],row["design"],row["top1"],row["value_nrmse"],row["old_quarter_top1"])
