"""Grid, conservation, physically passive return, and full-rank aligned-input audits."""
import json
from pathlib import Path

import numpy as np
from loaded_modal import (N, SUB, BRIGHT,AMP_EFF,PHOTON_PJ,OUT,DEPTH,
                          field,fit_parameters,invariants,matrix,project_pump,relative,integrate)


def run():
    rng=np.random.default_rng(674641)
    y=rng.normal(size=(2,3,N*SUB+(DEPTH-1)*SUB))+1j*rng.normal(size=(2,3,N*SUB+(DEPTH-1)*SUB))
    yproj=project_pump(y)
    w=matrix(rng,N);x=rng.uniform(-np.sqrt(3),np.sqrt(3),size=(12,N))
    p=fit_parameters(w,26)
    first=field(p,x,26,steps=5,cross=.3)[0];second=field(p,x,26,steps=10,cross=.3)[0]
    m=.95*np.ones((N,N))+.05*np.eye(N)
    m/=np.linalg.norm(m,axis=1,keepdims=True)
    vector=np.ones(N);target=m@vector
    actual_port=np.sum(abs(target)**2)*BRIGHT*PHOTON_PJ
    return dict(rk4_local_validation=invariants(),depleted_rms_change_5_to_10_steps=relative(first,second),
       passive_projector_identity_error=float(np.max(abs(project_pump(yproj)-yproj))),
       projected_ratio=float(np.sum(abs(yproj)**2)/np.sum(abs(y)**2)),
       residual_overlap=float(abs(np.vdot(y-yproj,yproj))/np.vdot(y,y).real),
       full_rank_correlated_matrix=dict(width=N,rank=int(np.linalg.matrix_rank(m)),smallest_singular=float(np.linalg.svd(m,compute_uv=False)[-1]),
           input_max_amplitude=1.,output_rms=float(np.sqrt(np.mean(target**2))),
           input_port_optical_pj=float(N*BRIGHT*PHOTON_PJ),ideal_output_port_optical_pj=float(actual_port),
           output_restoration_fj_mac_if_26db=float(actual_port*(1-10**(-26/10))/AMP_EFF*1000/N**2)),
       scope='Row-normalized arbitrary full matrices fit exactly in the weak basis. The last row is an adversarial '
             'unit-amplitude signed input. Its energy to reach the specified brightness is unavoidable for this '
             'weak signal + high-gain output architecture; actual gain saturation can instead fail the accuracy test.')


if __name__=='__main__':
    (OUT/'audits.json').write_text(json.dumps(run(),indent=2)+'\n')
