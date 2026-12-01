import json
from integrated_native import case
for n,k,l,tm in [(48,2,2,4),(32,2,2,3),(72,6,1,2)]:
    for seed in [101,159]:
        for sl in [4.,1.]:
            r=case(n,k,l,tm,25,100000,sl,.65,.03,40,.03,seed,'dense',10.,28.,3.01,True,versions='fresh')
            print(json.dumps(r,allow_nan=False),flush=True)
