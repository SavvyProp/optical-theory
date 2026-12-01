"""Does one TTT-linear update improve the true same-key prediction near convergence?"""
import json
from pathlib import Path

import numpy as np

from recall import WIDTH, normalize
from write_model import SFGWriter


def test(mode, steps=256, seed=41287):
    rng = np.random.default_rng(seed)
    writer = SFGWriter(mode)
    keys = normalize(rng.standard_normal((steps, WIDTH)))
    directions = normalize(rng.standard_normal((steps, WIDTH)))
    noise = rng.standard_normal((steps, WIDTH))/np.sqrt(WIDTH)
    # Each update is linear in the gradient. Compute two responses and combine
    # them for all residual amplitudes. Unit learning rate and unit-norm keys.
    to_target = np.stack([writer.delta(d,k)@k for d,k in zip(directions,keys)])
    to_read_error = np.stack([writer.delta(n,k)@k for n,k in zip(noise,keys)])
    rows=[]
    for floor in (0., .1):
        for residual in (.03,.10,.30,1.):
            errors = residual*(directions-to_target) + floor*to_read_error
            ratio = np.linalg.norm(errors,axis=1)/residual
            rows.append(dict(mode=mode, read_floor=floor, true_residual_norm=residual,
                             true_post_over_pre_rms=float(np.sqrt(np.mean(ratio**2))),
                             fraction_reduced_squared_loss=float(np.mean(ratio<1))))
    return rows


if __name__=="__main__":
    rows=[]
    for mode in ("ideal","scalar","dispersive","matched_replay"):
        rows.extend(test(mode))
    data=dict(seed=41287, independent_unit_keys=256, learning_rate=1., results=rows,
              scope="One squared-loss TTT-linear update per independent test. Normalize old prediction to norm one. Draw a known true residual direction, then add iid Gaussian noise of expected squared norm read_floor squared to the pre-write prediction sent to the learner. Compare post-write true output against target on the same key. Probe read is noiseless; loss includes physical update transfer only and pre-write read noise. Residual supplied in real native coordinates. No estimator or post hoc scale fit.")
    Path(__file__).with_name("recall-residual.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
