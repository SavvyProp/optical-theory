"""Combine two passing partial ideas and prospectively adapt the metered margin across W."""
import json
from functools import partial
from integrated_polar import PolStage
from scalar_gain_control import candidate
for gamma in [1.,.65]:
    reports=[]
    for sd in [1117,2221,3331,4447,5501,6607]:
        if reports:
            hist=reports[-3:]
            # Tune across previous independent W rather than tuning to the current test sample.
            gam=max(0.,min(.35,max(r['additional_target_gain_margin_db']-min(q[0] for q in r['heldout_projected_gain_db_quantiles']) for r in hist)+.02))
        else:gam=.10
        row=candidate(48,2,1,4,25,100000,sd,'calibrated',.01,.35,.03,gam,.5,stage_factory=partial(PolStage,gamma=gamma))
        row.update(polarization_strength_ratio=gamma,phase_matched_polarizations=2,pump_polarization_frequency_pairs=190,
                   true_compute_visits=24,source_teeth=95,span_thz=2.35,independent_prior_seeds=[r['seed'] for r in reports[-3:]])
        reports.append(row);print(json.dumps(row,allow_nan=False),flush=True)
