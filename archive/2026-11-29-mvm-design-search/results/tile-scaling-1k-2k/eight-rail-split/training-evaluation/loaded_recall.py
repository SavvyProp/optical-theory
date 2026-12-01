"""Close the TTT residual feedback loop using actual 66-visit finite-window DFG reads.

Run OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python loaded_recall.py.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from recall import CUE_COSINE, WIDTH, episode, score
from write_model_loaded import (isolated_tile, physical_increment, sfg_program,
                                writer_calibration)

HERE = Path(__file__).resolve().parent
CHECKPOINTS = (32, 64, 128)
SETTINGS = ("digital", "nominal_scalar", "registered_scalar", "registered_scalar_noisy")
FIXTURE = None


def setup():
    global FIXTURE
    config, device, _, encoder, basis, compiler = isolated_tile()
    responses, gains = writer_calibration(config, encoder, compiler)
    FIXTURE = encoder, basis, compiler, responses, gains, device


def replay(args, prepared=None):
    """Supply (fresh zero sim, encoder U, real basis, SFG response, fixed pump gain) for another fixture."""
    seed, setting, max_load, *tasks = args
    task = tasks[0] if tasks else "random"
    keys, values, cues = episode(task, seed)
    root_n = np.sqrt(WIDTH)
    physical = setting != "digital"
    noisy = setting.endswith("_noisy")
    if physical:
        if prepared is None:
            encoder, basis, compiler, responses, gains, _ = FIXTURE
            sim = compiler(np.zeros((WIDTH,WIDTH)))
            gain = gains[setting.removesuffix("_noisy")]
            response = responses[setting.split("_")[0]]
        else:
            sim, encoder, basis, response, gain = prepared
    else:
        state = np.zeros((WIDTH,WIDTH))

    def predict(queries, rng_seed):
        if not physical:
            return queries @ state.T
        # The source has unit logical coordinate RMS. Values/keys in the TTT
        # problem have norm one. Undo only this fixed input convention on decode.
        x = sim.encode((root_n * queries) @ basis.T)
        rng = np.random.default_rng(rng_seed)
        # Each access launches the entire current matrix pump and a full OPA
        # reference, and clears the return modes. Probe batches cannot modify
        # future learning via carry-over or the amplifier's reservoir.
        sim.carry = None
        sim.gain_cell.res = None
        sim.gain_cell.opacalls = 0
        sim.gain_cell.rng_opa = np.random.default_rng([11331, *rng_seed])
        raw, _, _ = sim.flow(x, None, None, rng, training=not noisy)
        emitted, clean, *_ = sim.amplifier(raw, None, rng)
        return (sim.decode(emitted if noisy else clean) @ basis).real / root_n

    rows = []
    for step,(k,v) in enumerate(zip(keys[:max_load], values[:max_load]),1):
        pred = predict(k[None,:], [10194,seed,step])[0]
        err = v - pred
        if physical:
            increment = sfg_program(np.outer(encoder @ err, encoder @ k), response) * gain
            sim.pumps += physical_increment(sim, increment)
        else:
            state += np.outer(err,k)
        if step not in CHECKPOINTS:
            continue
        for code, probes in enumerate((keys[:step], cues[:step])):
            prediction = []
            for offset in range(0,step,8):
                prediction.extend(predict(probes[offset:offset+8],[58123,seed,step,code,offset]))
            targets = values[:step]
            out = np.asarray(prediction)
            statistics = score(out,targets,targets,np.arange(step))
            statistics["real_output_rms_over_target"] = np.linalg.norm(out)/np.linalg.norm(targets)
            statistics["projection_on_target"] = np.vdot(out,targets).real/np.vdot(targets,targets).real
            rows.append(dict(seed=seed, case=setting, load=step, chance=1/step,
                             cue_cosine=(1.,CUE_COSINE)[code], **statistics))
        print(seed,setting,step,[(round(float(r["top1"]),3),round(float(r["value_nrmse"]),3)) for r in rows[-2:]],flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=[0,1])
    parser.add_argument("--settings",nargs="+",choices=SETTINGS,default=list(SETTINGS))
    parser.add_argument("--task",choices=("random","orthogonal"),default="random")
    parser.add_argument("--max-load",choices=CHECKPOINTS,type=int,default=128)
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--output",type=Path,default=HERE/"loaded_recall.json")
    args = parser.parse_args()
    work = [(s,name,args.max_load,args.task) for name in args.settings for s in args.seeds]
    if args.workers==1:
        setup()
        results=[row for item in work for row in replay(item)]
    else:
        with ProcessPoolExecutor(max_workers=args.workers,initializer=setup) as pool:
            results = [row for rows in pool.map(replay,work) for row in rows]
    summary=[]
    for name in args.settings:
        for n in CHECKPOINTS:
            if n>args.max_load:
                continue
            for cos in (1.,CUE_COSINE):
                group=[row for row in results if row["case"]==name and row["load"]==n and row["cue_cosine"]==cos]
                cols=("top1","value_nrmse","cosine","old_quarter_top1","new_quarter_top1",
                      "real_output_rms_over_target","projection_on_target")
                summary.append(dict(case=name, load=n, cue_cosine=cos,
                                **{k:float(np.mean([r[k] for r in group])) for k in cols}))
    data=dict(width=WIDTH,learning_rate=1.,task=args.task, settings=args.settings, seeds=args.seeds, results=results, summary=summary,
              keys="Unit-norm real keys, independently isotropic for task=random or random orthonormal for task=orthogonal, with independent unit-norm values. Score after 32/64/128 sequential writes; each query chooses among all current targets. 0.7 cues add orthogonal perturbation; chance=1/load.",
              read="Isolated one-rail F132 two-parity 9 mm RF, scalar projected-nonlinearity 3T archival DFG and output OPA. First 128 keys of the specified recall.py cohorts. Source amplitude sqrt(128)*k for unit logical RMS, output divided by sqrt(128). Every token uses its own finite-window optical prediction, decoded in real coordinates. Neither chain uses a fitted post-read amplitude. Matrix-guide and OPA quantum noise disabled for nominal and registered clean fields; registered_scalar_noisy uses archive stochastic guide/read settings and emitted restored field, clearing previous native fields at each access. Both use a fresh OPA reservoir each time. No Gaussian surrogate floor added.",
              write="A zero matrix is compiled once, then only physical SFG spectral increments change the pump fields. Weak, synchronized 66-visit SFG; aperture and calibration from write_model_loaded.py. Two fixed complex gains, inferred from 20 separate dense calibration matrices. Registered case adds half of one 0.31566 ps Fourier increment of fixed launch timing. Correction sign uses target minus the actual read. No matrix recompilation inside learner. Numeric real residual formation and optical re-encoding are ideal.",
              storage="Ideal storage of the updated full pump waveforms, freshly launched on every read. Read depletion and write losses do not persist in the stored memory. Probe batches do not affect training updates. This is a loaded scalar-DFG read plus weak SFG write; no measured type-II hardware, loaded SFG write, fiber drift or end-to-end optical error-generator model.",
              provenance=["write_model_loaded.py","recall.py","../rf9-L2-unity.json"])
    args.output.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
