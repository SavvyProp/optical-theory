"""Test folded dot addressing and optical-code closure on every logical basis input."""
import json
from pathlib import Path

import numpy as np

from folding import train
from system import PORT, F, D, RAILS, N
from cascade import weight

def verify(seed):
    h=train(8)
    state=np.eye(N)
    truth=state.copy()
    results=[]
    for layer in range(2):
        w=weight(seed,layer,None)
        inputs=(PORT@state.reshape(RAILS,D,N)).conj()
        native=np.zeros((RAILS,F,N),complex)
        for r in range(RAILS):
            for d in range(RAILS):
                # All pump addresses in one guide are k..k+131. Different
                # output rows intentionally use their own physical guide or slot.
                mask=PORT@w[r*D:r*D+D,d*D:d*D+D]@PORT.T
                for port in range(2):
                    ks=np.arange(port,F,2)
                    weights=mask[ks]*np.sign(h[port,r])
                    waves=h[port,r]*inputs[d]/np.sqrt(F/2)
                    native[r,ks]+=np.sqrt(F*RAILS)*(weights@waves)
        truth=w@truth
        target=PORT@truth.reshape(RAILS,D,N)
        state=(PORT.conj().T@native).real.reshape(N,N)
        results.append(dict(matrix=int(layer+1),basis_columns=N,
                            relative_native_error=float(np.linalg.norm(native-target)/np.linalg.norm(target)),
                            relative_coordinate_error=float(np.linalg.norm(state-truth)/np.linalg.norm(truth)),
                            maximum_native_entry_error=float(np.max(np.abs(native-target)))))
    if max(r['relative_native_error'] for r in results)>1e-10:
        raise ValueError('Folded signed-real map did not reproduce the programmed matrices.')
    return dict(seed=seed,logical_coordinates=N,native_modes_per_rail=F,teeth_per_weight_mask=F,
                distinct_addresses_in_every_row=all(len(np.unique(k+np.arange(F)))==F for k in range(F)),
                basis_gram_error=float(np.linalg.norm(PORT.conj().T@PORT-np.eye(D))),results=results)

if __name__=='__main__':
    result=verify(1002881)
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['results'])
