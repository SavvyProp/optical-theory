"""Check the weak stationary DFG compiler from pump teeth to all physical columns of a coded dense matrix."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import json
import numpy as np
from stationary_edge import HERE, pair_code, native_basis
import stationary_basis as sb

def certificate(h,F,d,L,g,kind):
    rng=np.random.default_rng(173239);n=h*d;W=rng.normal(size=(n,n))/np.sqrt(n)
    C=pair_code(F,'flat');B,proof=native_basis(SimpleNamespace(k=F,T=40.,hermitian=True,logical_to_teeth=C),d,1.2,kind)
    U=np.kron(np.eye(h),C@B);physical=U@W@U.T;W2=rng.normal(size=W.shape)/np.sqrt(n)
    if np.linalg.matrix_rank(W)!=n:raise ValueError('Accidental singular matrix.')
    y=physical@U.conj();next_field=(U@W2@U.T)@y.conj()
    er=np.linalg.norm(y-U@W)/np.linalg.norm(W);er2=np.linalg.norm(next_field-U@W2@W)/np.linalg.norm(W2@W)
    with patch.object(sb,'make_w',return_value=physical):
        a=sb.audit(h,L,F,g,25.)
    if max(er,er2)>1e-11:raise ValueError('The physical encoding or conjugation convention failed.')
    return dict(logical_n=n,physical_real_tooth_slots=h*F,physical_compiler=a,logical_port=proof,
          all_logical_columns_max_error=np.max(abs(y-U@W)),weak_relative_error=float(er),weak_two_layers_error=float(er2))
if __name__=='__main__':
    rows=[certificate(*cfg) for cfg in [(2,68,64,2,1,None),(2,68,64,2,2,None),(2,68,64,2,1,'guard-cardinal'),
                (2,108,96,2,2,None),(2,132,128,2,1,None),(3,72,64,2,2,None),
                (4,52,48,1,1,None),(4,68,64,2,1,None),(2,80,64,2,1,'raised-cosine-4'),
                (4,72,64,2,2,None),(3,100,96,2,2,None),(3,100,96,2,2,'raised-cosine-4')]]
    (HERE/'coded-port-basis.json').write_text(json.dumps(rows,indent=1)+'\n')
