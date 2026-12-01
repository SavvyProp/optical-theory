"""Train a scalar selective gate end-to-end for held-out delayed-vector copy."""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from tolerance import DELAYS, SEEDS, WIDTH, normalize, score, summarize
from collections import defaultdict

HERE = Path(__file__).resolve().parent
MARK_STD = .35


def fit_gate(seed):
    rng = np.random.default_rng([20081,seed])
    mark = rng.random((64,256)) < .125
    mark[0] = True
    z = 2.*mark-1. + MARK_STD*rng.standard_normal(mark.shape)

    def objective(params):
        gates = expit(params[0]*z+params[1])
        var = np.zeros(z.shape[1])
        cross = np.zeros_like(var)
        loss = 0.
        # Exact expected squared value loss over the independent isotropic
        # values. E||h||^2 and E<h,latest target> suffice for the computation.
        for update, g in zip(mark,gates):
            var = (1-g)**2 * var + g**2
            cross = np.where(update,g,(1-g)*cross)
            loss += np.mean(1+var-2*cross)
        return loss/len(gates) + 1.e-5*np.vdot(params,params)

    fitted = minimize(objective, [1.,0.],method="BFGS",options={"gtol":1.e-7})
    if not fitted.success:
        raise RuntimeError(fitted.message)
    return fitted.x


def main():
    fits = [fit_gate(seed) for seed in range(3)]
    groups, contrast = defaultdict(list), []
    cases = [(s,r) for s in (0.,.01,.03,.15) for r in (0.,.10,.16)]
    for seed in SEEDS:
        slope, bias = fits[seed % len(fits)]
        rng = np.random.default_rng([17529,seed])
        target = normalize(rng.standard_normal((WIDTH,WIDTH)))
        old = normalize(rng.standard_normal(target.shape))
        sign = 1+MARK_STD*rng.standard_normal((WIDTH,1))
        g = expit(slope*sign+bias)
        start = (1-g)*old + g*target
        contrast.append(float(g.mean()))
        states = {s:start.copy() for s in sorted(set(s for s,_ in cases))}
        for step in range(1,max(DELAYS)+1):
            x = normalize(rng.standard_normal(target.shape))
            z = -1+MARK_STD*rng.standard_normal((WIDTH,1))
            g = expit(slope*z+bias)
            write_noise = rng.standard_normal(target.shape)/np.sqrt(WIDTH)
            for s,h in states.items():
                h *= 1-g
                h += g*x
                h += s*write_noise
            if step not in DELAYS:
                continue
            read_noise = rng.standard_normal(target.shape)/np.sqrt(WIDTH)
            for s,r in cases:
                h = states[s]
                y = h + r*np.linalg.norm(h,axis=1,keepdims=True)*read_noise
                sc = score(y,target,target,np.arange(WIDTH))
                groups[step,s,r].append({k:float(sc[k]) for k in ("top1","value_nrmse","cosine")})
    obj = dict(
        width=WIDTH, fits=[list(f) for f in fits], seeds=SEEDS, delays=DELAYS,
        fit="Three independent training seeds. Each sees 256 sequences of length 64. Each input has a unit isotropic 128-D value and a marker feature z = +/-1 + Normal(0,0.35^2); marker probability 1/8. Only latent marker labels define the target vector. The learned gate sees z and stores h=(1-g)h+g*x, g=sigmoid(w*z+b). Optimize exact expected squared error to the latest marked target (integrate out isotropic values exactly using their second moments) + 1e-5*(w^2+b^2). The two gate parameters are fit with BFGS before evaluation. Input and output value pathways are identity, with no codebook-trained classifier.",
        test="One previously occupied state, one new marked vector, then L independent unmarked distractors and one read. Every trajectory sees noisy markers and new unit vectors, including the first replacement after an arbitrary previous value. Twelve independent holdout seeds split over three trained gates, each with 128 held values ranked within its episode. Hold lengths up to 128 exceed training sequence length. Gaussian write noise is independent each hold and has fixed RMS vector norm state_sigma relative to the ideal unit stored value. Read noise is relative to actual output. Both added digitally. Mark detection ambiguity and finite gate contrast remain in zero-noise runs. This tests a learned scalar-selective vector recurrence, not a trained Mamba LM, optical gate implementation, or arbitrary multi-association test.",
        mean_first_write_gate=float(np.mean(contrast)), results=summarize(groups,("lag","state_sigma","read_sigma")))
    (HERE/"learned_gate.json").write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
