"""Exercise the finite-window type-II read, SFG increment and TTT feedback together.

OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python type_ii_association.py [--task orthogonal]
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from loaded_recall import replay
from type_ii import pair_aperture
from type_ii_read import material_fixture
from write_model import N, native_encoder
from write_model_loaded import spectra, sfg_program

HERE = Path(__file__).resolve().parent


def run(setting):
    length, shaped, task = setting
    guide, _, basis, compiler = material_fixture(length)
    zero_W = np.zeros((N,N))
    zero = compiler(zero_W)
    u = native_encoder()
    aperture = pair_aperture(length)
    shift = np.exp(-2j*np.pi*zero.uclock*np.arange(len(u)))
    response = aperture * shift[None,:]
    if shaped:
        transfer = aperture**2
        rowgain = transfer.sum(axis=1) / np.square(transfer).sum(axis=1)
        response *= rowgain[:,None]
    background = spectra(zero)
    rng = np.random.default_rng(67149)
    powers = np.zeros(2)
    projection = np.zeros(2, complex)
    for _ in range(20):
        W = rng.normal(size=(N,N))/np.sqrt(N)
        native = sfg_program(u@W@u.T, response)
        reference = spectra(compiler(W))-background
        powers += np.square(abs(native)).sum(axis=(0,2))
        projection += (native.conj()*reference).sum(axis=(0,2))
    gain = (projection/powers)[None,:,None]
    rows = []
    for seed in (0,1):
        prep = (compiler(zero_W), u, basis, response, gain)
        rows.extend(replay((seed, "type_ii_noisy", 128, task), prepared=prep))
        print(f"Completed {length} mm, shaped={shaped}, episode {seed}",flush=True)
    return dict(length_mm=length, shaped_error=shaped, records=rows,
                read_material_eta_per_W_cm2=guide.eta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("random", "orthogonal"), default="random")
    args = parser.parse_args()
    cases=[(.35,False,args.task),(.75,False,args.task),(.75,True,args.task)]
    with ProcessPoolExecutor(max_workers=len(cases)) as pool:
        outputs=list(pool.map(run,cases))
    digital=[]
    for seed in (0,1):
        digital.extend(replay((seed,"digital",128,args.task)))
    result=dict(task=args.task, reference="../rf9-selected-heldout-L2.json",
                scope="One cell, 6.5 mm OPA at 43 dB, 9 mm native gates and 200 ps lap. Archived projected type-II coupon with first-order group indices, 5.6/(W cm^2) peak normalized efficiency and optimistic 0.5/1 dB per cm loss; 24 GHz tooth spacing and zero unknown excess, separate paths dispersion-compensated. The nonlinear 3-period DFG read uses the archived stochastic guide, switch and terminal model. SFG increments use synchronized weak mixing, calibrated on 20 independent dense matrices; their signed magnitude, coherence and add-back to the stored packet are ideal. The fixed 0.15783 ps signal registration is included. Reinitialize the OPA pump and launch the current stored field on each read. Training-noise budget, depletion persisting across writes, and retention untested. Two independent key/value streams, one device, matched digital comparison; no learned checkpoint or experimental measurement.",
                digital=digital,cases=outputs)
    name = "type_ii_association.json" if args.task == "random" else "type_ii_association_orthogonal.json"
    (HERE/name).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    main()
