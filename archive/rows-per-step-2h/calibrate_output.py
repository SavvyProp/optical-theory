"""Learn a fixed native-output correction from physically propagated calibration probes."""
import argparse
from inspect import signature
import json
from pathlib import Path

import numpy as np

import system_replay as replay

HERE = Path(__file__).resolve().parent
DEST = HERE/"calibration"
SEEDS = (935031,780739,301373)


def coordinates(waves):
    fs = waves.shape[-1]//3
    spectrum = np.fft.fft(waves[...,fs:2*fs],axis=-1)[...,:replay.F]/fs
    return replay.archive.logical_coordinates(spectrum)


def read_probes(spec, workers):
    pairs = []
    original = replay.stage
    parameters = signature(original)
    def capture(*args,**kwargs):
        call = parameters.bind(*args,**kwargs).arguments
        truth, waves, report = original(*args,**kwargs)
        if call["inputs"] is None:
            target = truth
        else:
            w = replay.archive.weight(call["seed"],call["layer"],call["stress"])
            target = (coordinates(call["inputs"]).conj() @ w.T).real
        pairs.append((target.reshape(-1,128),coordinates(waves).real.reshape(-1,128)))
        return truth,waves,report
    replay.stage = capture
    try:
        result = replay.evaluate(spec,workers=workers)
    finally:
        replay.stage = original
    return np.concatenate([v[0] for v in pairs]),np.concatenate([v[1] for v in pairs]),result


def fit(x,y,fold,radius,regularizer):
    """Projection repeated at each optical frequency residue can mix coordinates F/R apart."""
    transfer = np.eye(128)
    for destination in range(128):
        inputs = sorted({destination+i+j*132//fold
                         for i in range(-radius,radius+1) for j in range(-fold,fold)
                         if 0 <= destination+i+j*132//fold < 128})
        a = x[:,inputs]
        prior = np.zeros(len(inputs))
        prior[inputs.index(destination)] = 1.
        amount = regularizer*len(x)
        transfer[destination,inputs] = np.linalg.solve(a.T@a+amount*np.eye(len(inputs)),
                                                      a.T@y[:,destination]+amount*prior)
    return transfer


def experiment(m, mirror, workers, calls):
    DEST.mkdir(exist_ok=True)
    ref = "37-64-natural" if m==64 else "38-32-natural"
    spec = json.loads((HERE/"replay/settings"/(ref+".json")).read_text())
    spec.update(mirror=mirror, calls=calls, input={"family":"variable","burst":4,"electrode_mm":6.})
    spec["system"].update(slot_ps=128.)
    tag = f"m{m}-"+("mirror" if mirror else "direct")
    spectra = []
    for seed in SEEDS:
        spec["seed"] = seed
        spec["name"] = "probe-"+tag+"-"+str(seed)
        npz = DEST/(spec["name"]+".npz")
        if npz.exists():
            with np.load(npz) as d:
                spectra.append((d["expected"],d["received"]))
            continue
        x,y,control = read_probes(spec,workers)
        np.savez_compressed(npz,expected=x,received=y)
        replay.write_json(DEST/(spec["name"]+".json"),control)
        spectra.append((x,y))
        print("calibrated",tag,seed,len(x),flush=True)
    ranked = []
    xtrain,ytrain=[np.concatenate(v[:2]) for v in zip(*spectra)]
    xcheck,ycheck=spectra[2]
    for radius in (0,1,2,3):
        for ridge in (.01,.08,.25,.65):
            model=fit(xtrain,ytrain,128//m,radius,ridge)
            err=np.linalg.norm(xcheck@model.T-ycheck)/np.linalg.norm(ycheck)
            ranked.append((err,radius,ridge))
    err,radius,ridge=min(ranked)
    xall,yall=[np.concatenate(v) for v in zip(*spectra)]
    model=fit(xall,yall,128//m,radius,ridge)
    u,s,vh=np.linalg.svd(model,full_matrices=False)
    correction=(vh.T*(1/np.clip(s,.70,1.40)))@u.T
    np.savez_compressed(DEST/(tag+".npz"),correction=correction)
    report=dict(spec=spec,training_seeds=list(SEEDS[:2]),selection_seed=SEEDS[-1],final_fit_seeds=list(SEEDS),
                probes_per_seed=len(xcheck),selected_radius=radius,selected_ridge=ridge,
                uncorrected_coordinate_rms=float(np.linalg.norm(xcheck-ycheck)/np.linalg.norm(ycheck)),
                regression_residual_on_selection=float(err),singular_range=[float(s.min()),float(s.max())],
                mean_pump_norm_ratio=float(np.sum(abs(correction)**2)/128),
                estimated_forward_error_after_calibration_only=True)
    replay.write_json(DEST/(tag+".json"),report)
    # Use an independent matrix pair and keep a matched direct control.
    for corrected in (False,True):
        specimen=dict(spec,seed=620117,calls=6,name="cal-"+tag+("-fit" if corrected else "-control"))
        specimen["system"]=dict(spec["system"],nodes=16)
        if corrected:
            specimen["output_prefilter"]="calibration/"+tag+".npz"
        replay.write_json(DEST/(specimen["name"]+"-spec.json"),specimen)
        final=replay.evaluate(specimen,workers=workers)
        replay.write_json(DEST/(specimen["name"]+"-result.json"),final)
        print(specimen["name"],final["mean_total_fj"],final["one_stage_rms"],final["two_stage_rms"],flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--calls",type=int,default=4)
    args=parser.parse_args()
    for m,mirror in ((32,True),(64,True),(32,False),(64,False)):
        experiment(m,mirror,args.workers,args.calls)
