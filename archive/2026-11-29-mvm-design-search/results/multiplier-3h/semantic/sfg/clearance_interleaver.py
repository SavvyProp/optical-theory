import json
from interleaved_loops import model
for n,k,l in [(48,2,2),(64,4,1),(48,3,2),(64,3,1),(32,2,2)]:
    if n%(k*l):continue
    for tm in [3,4,2,5]:
        for loss,er,gate in [(0.,300.,0.),(.03,40,.03),(.1,40,.05),(.1,30,.05),(.3,25,.1)]:
            try:r=model(n,k,l,tm,25,100000,101,loss,12.,er,gate,routing='clearance_gates')
            except ValueError as e:
                print(json.dumps(dict(n=n,k=k,l=l,tm=tm,propagation_db_cm=loss,scheduled=False,reason=str(e))),flush=True);continue
            print(json.dumps(r,allow_nan=False),flush=True)
