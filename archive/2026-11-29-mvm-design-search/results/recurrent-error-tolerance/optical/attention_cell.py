"""Match normalized positive-feature attention and a delta rule in the archived tile.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python attention_cell.py --model loaded
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python attention_cell.py --model weak
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parents[1] / "tile-scaling-1k-2k/eight-rail-split/training-evaluation"
sys.path.insert(0, str(PRIOR))
from write_model import F, N, SFGWriter, native_encoder
from write_model_loaded import physical_increment, sfg_program, spectra
from type_ii import pair_aperture
from type_ii_read import material_fixture

LOADS = (32, 64, 128, 256)
DEN_SCALE = .25
DEN_AXIS = np.random.default_rng(78341).normal(size=N)
DEN_AXIS /= np.linalg.norm(DEN_AXIS)


def episode(seed, count):
    if count == 256:
        first = episode(seed,128)
        second = episode(10000+seed,128)
        return tuple(np.concatenate(pair) for pair in zip(first,second))
    rng = np.random.default_rng([39541, seed])
    keys = np.zeros((count, N))
    cues = keys.copy()
    for key, cue in zip(keys, cues):
        order = rng.permutation(N)
        key[order[:4]] = .5
        cue[order[1:5]] = .5
    values = rng.normal(size=(count, N))
    values -= np.outer(values @ DEN_AXIS, DEN_AXIS)
    values /= np.linalg.norm(values, axis=1, keepdims=True)
    return keys, cues, values


def decode(out, rule):
    projection = out @ DEN_AXIS
    value = out - np.outer(projection, DEN_AXIS)
    if rule == "attention":
        denom = projection / DEN_SCALE
        # No clipping is used. Record nonpositive denominators as a failure.
        return value / denom[:, None], denom
    return value, None


def metrics(raw, digital, targets, rule, external_z=False):
    reference, exact_denom = decode(digital, rule)
    approx_value = raw - np.outer(raw@DEN_AXIS,DEN_AXIS)
    if external_z:
        observed, denom = approx_value/exact_denom[:,None],None
    else:
        observed, denom = decode(raw, rule)
    nrmse = lambda a,b: float(np.linalg.norm(a-b)/np.linalg.norm(b))
    correct = np.argmax(observed @ targets.T, axis=1) == np.arange(len(targets))
    ref_correct = np.argmax(reference @ targets.T, axis=1) == np.arange(len(targets))
    data = dict(top1=float(correct.mean()), oldest_top1=float(correct[:len(targets)//4].mean()),
                digital_top1=float(ref_correct.mean()), nrmse_to_digital=nrmse(observed,reference),
                value_nrmse=nrmse(observed,targets), digital_value_nrmse=nrmse(reference,targets))
    if denom is not None:
        protected = approx_value/exact_denom[:,None]
        data.update(denom_nrmse=nrmse(denom,exact_denom),
                    protecting_z_nrmse=nrmse(protected,reference),
                    nonpositive_denominators=int(np.sum(denom<=0)),
                    min_denom=float(denom.min()), ideal_min_denom=float(exact_denom.min()))
    return data


def response_for(length, shaped):
    ap = pair_aperture(length)
    response = ap.copy()
    if shaped:
        a2 = ap**2
        response *= (a2.sum(axis=1)/(a2*a2).sum(axis=1))[:,None]
    return response


def writer_for(length, shaped):
    ap = pair_aperture(length)
    writer = SFGWriter("scalar", fields=(ap, np.zeros((2,F))))
    if shaped:
        writer.transfer = response_for(length, True)*ap
    return writer


def loaded_setup(length, shaped):
    _,_,basis,compiler = material_fixture(length)
    zeros = np.zeros((N,N))
    sim = compiler(zeros)
    encoder = native_encoder()
    response = response_for(length, shaped) * np.exp(-2j*np.pi*sim.uclock*np.arange(F))[None,:]
    background = spectra(sim)
    projection, energy = np.zeros(2,complex), np.zeros(2)
    rng = np.random.default_rng(67149)
    for _ in range(20):
        W = rng.normal(size=(N,N))/np.sqrt(N)
        native = sfg_program(encoder@W@encoder.T,response)
        ref = spectra(compiler(W))-background
        projection += (native.conj()*ref).sum(axis=(0,2))
        energy += np.square(abs(native)).sum(axis=(0,2))
    return basis, compiler, encoder, response, (projection/energy)[None,:,None]


def loaded_read(sim, basis, queries, seed):
    fields = sim.encode((np.sqrt(N)*queries) @ basis.T)
    emitted = loaded_field(sim,fields,seed)
    return (sim.decode(emitted) @ basis).real / np.sqrt(N)


def loaded_field(sim, fields, seed):
    rng = np.random.default_rng(seed)
    # Exactly the archive's noisy-output read with cleared previous data and OPA.
    sim.carry = None
    sim.gain_cell.res = None
    sim.gain_cell.opacalls = 0
    sim.gain_cell.rng_opa = np.random.default_rng([11331,*seed])
    raw, _, _ = sim.flow(fields,None,None,rng,training=False)
    emitted,*_ = sim.amplifier(raw,None,rng)
    return emitted


def run(condition):
    model,length,shaped,retain = condition
    nsteps = 128 if model == "loaded" else 256
    seeds = range(2 if model == "loaded" else 8)
    rows = []
    if model == "loaded":
        basis, compiler, encoder, response, gain = loaded_setup(length,shaped)
    else:
        writer = writer_for(length,shaped)
    for seed in seeds:
        keys,cues,values = episode(seed,nsteps)
        for rule in ("attention","delta"):
            state = np.zeros((N,N))
            exact = state.copy()
            if model == "loaded":
                sim = compiler(state)
                initial = sim.pumps.copy()
            for step,(k,v) in enumerate(zip(keys,values),1):
                if rule == "attention":
                    exact_g = g = v + DEN_SCALE*DEN_AXIS
                else:
                    exact_g = v - exact@k
                if model == "loaded":
                    sim.pumps = initial + retain*(sim.pumps-initial)
                    if rule == "delta":
                        pre = loaded_read(sim,basis,k[None,:],[10194,seed,step])[0]
                        # Projection enforces equal 127D value coordinates as attention.
                        pre = pre - (pre @ DEN_AXIS)*DEN_AXIS
                        g = v - pre
                    inc = sfg_program(np.outer(encoder@g,encoder@k),response)*gain
                    sim.pumps += physical_increment(sim,inc)
                else:
                    state *= retain
                    if rule == "delta":
                        pre = state@k
                        g = v - (pre - (pre @ DEN_AXIS)*DEN_AXIS)
                    state += writer.delta(g,k)
                exact += np.outer(exact_g,k)
                if step not in LOADS:
                    continue
                states = [("optical_write", sim if model=="loaded" else state)]
                # Fresh digital calculation and external pump compiler on the same guide.
                if model == "loaded" and retain==1 and rule=="attention" and not shaped:
                    try:
                        states.append(("digital_state_loaded_dfg",compiler(exact)))
                    except ValueError as exc:
                        rows.append(dict(length_mm=length,shaped=shaped,retain=retain,rule=rule,
                                         step=step,seed=seed,variant="digital_state_loaded_dfg",
                                         rejected=str(exc)))
                for variant, device in states:
                    for ci,allq in enumerate((keys,cues)):
                        q = allq[:step]
                        if model == "loaded":
                            out = np.concatenate([loaded_read(device,basis,q[j:j+8],
                                                  [58123,seed,step,ci,j]) for j in range(0,step,8)])
                        else:
                            out = q @ device.T
                        rows.append(dict(length_mm=length,shaped=shaped,retain=retain,rule=rule,
                                         step=step,seed=seed,variant=variant,cue_cosine=(1.,.75)[ci],
                                         **metrics(out,q@exact.T,values[:step],rule)))
            print(model, length, shaped, retain, seed, rule, flush=True)
    return rows


def summary(rows):
    groups = {}
    for r in rows:
        if "rejected" in r:
            continue
        group = tuple(r[k] for k in ("length_mm","shaped","retain","rule","step","variant","cue_cosine"))
        groups.setdefault(group,[]).append(r)
    out = []
    for group,samples in groups.items():
        row = dict(zip(("length_mm","shaped","retain","rule","step","variant","cue_cosine"),group))
        for metric in ("top1","oldest_top1","digital_top1","nrmse_to_digital","value_nrmse","digital_value_nrmse",
                       "denom_nrmse","protecting_z_nrmse","nonpositive_denominators"):
            if metric in samples[0]:
                row[metric] = float(np.mean([s[metric] for s in samples]))
        out.append(dict(episodes=len(samples),**row))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=("weak","loaded"),required=True)
    args = parser.parse_args()
    cases = [(args.model,l,s,1.) for l,s in ((.35,False),(.75,False),(.75,True))]
    if args.model=="weak":
        cases += [(args.model,.35,False,r) for r in (.999,.995,.99)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        records = sum(pool.map(run,cases),[])
    result = dict(model=args.model,seed_base=39541,value_dim=N-1,kernel_features=N,
                  denominator_scale=DEN_SCALE,aggregates=summary(records),episodes=records)
    (HERE/(args.model+".json")).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
